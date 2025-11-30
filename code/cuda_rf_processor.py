import numpy as np
import cupy as cp
from numba import cuda
import torch
import time
from typing import Dict, List, Tuple, Optional

class CUDARFDataProcessor:
    """
    CUDA-accelerated RF data processing for the NeRF visualization system.
    Provides GPU-accelerated versions of the most computationally intensive
    operations in the RF data processing pipeline.
    """
    
    def __init__(
        self,
        feature_dim: int = 6,          # RF signal feature dimensions
        use_kalman_filter: bool = True,    # Apply Kalman filtering for signal smoothing
        spatial_resolution: Tuple[int, int, int] = (64, 64, 64),  # 3D grid resolution
        frequency_bands: List[Tuple[float, float]] = None  # Frequency bands to analyze
    ):
        self.feature_dim = feature_dim
        self.use_kalman_filter = use_kalman_filter
        self.spatial_resolution = spatial_resolution
        
        # Default frequency bands if not provided
        if frequency_bands is None:
            self.frequency_bands = [
                (2.4, 2.5),     # 2.4 GHz WiFi
                (5.1, 5.8),     # 5 GHz WiFi
                (0.9, 0.93),    # GSM
                (1.8, 1.9),     # LTE bands
                (3.4, 3.6),     # 5G mid-band
                (24.0, 29.0)    # 5G mmWave
            ]
        else:
            self.frequency_bands = frequency_bands
        
        # Initialize Kalman filter parameters if needed
        if use_kalman_filter:
            self._init_kalman_filter()
    
    def _init_kalman_filter(self):
        """Initialize Kalman filter for signal processing using CuPy"""
        # State transition matrix (constant velocity model)
        self.A = cp.array([
            [1, 0, 0, 1, 0, 0],  # x position, y position, z position, x velocity, y velocity, z velocity
            [0, 1, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 1],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ], dtype=cp.float32)
        
        # Measurement matrix (we observe only positions)
        self.H = cp.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ], dtype=cp.float32)
        
        # Process noise covariance
        self.Q = cp.eye(6, dtype=cp.float32) * 0.01
        
        # Measurement noise covariance
        self.R = cp.eye(3, dtype=cp.float32) * 0.1
        
        # Initial state covariance
        self.P = cp.eye(6, dtype=cp.float32)
    
    @cuda.jit
    def _process_iq_kernel(input_data, output_features, freq_bins, feature_params):
        """CUDA kernel for processing IQ data"""
        i = cuda.grid(1)
        if i < input_data.shape[0]:
            # Extract parameters
            band_start_idx = feature_params[i, 0]
            band_end_idx = feature_params[i, 1]
            feature_idx = feature_params[i, 2]
            operation = feature_params[i, 3]
            
            # Compute feature based on operation type
            if band_end_idx > band_start_idx:
                if operation == 0:  # Mean
                    sum_value = 0.0
                    count = 0
                    for j in range(band_start_idx, band_end_idx):
                        sum_value += input_data[j]
                        count += 1
                    if count > 0:
                        output_features[feature_idx] = sum_value / count
                elif operation == 1:  # Max
                    max_value = 0.0
                    for j in range(band_start_idx, band_end_idx):
                        if input_data[j] > max_value:
                            max_value = input_data[j]
                    output_features[feature_idx] = max_value
                elif operation == 2:  # Std (simplified)
                    # First pass: compute mean
                    sum_value = 0.0
                    count = 0
                    for j in range(band_start_idx, band_end_idx):
                        sum_value += input_data[j]
                        count += 1
                    mean = sum_value / count if count > 0 else 0
                    
                    # Second pass: compute variance
                    sum_squared_diff = 0.0
                    for j in range(band_start_idx, band_end_idx):
                        diff = input_data[j] - mean
                        sum_squared_diff += diff * diff
                    variance = sum_squared_diff / count if count > 0 else 0
                    output_features[feature_idx] = variance**0.5  # sqrt for std
                elif operation == 3:  # Sum
                    sum_value = 0.0
                    for j in range(band_start_idx, band_end_idx):
                        sum_value += input_data[j]
                    output_features[feature_idx] = sum_value
    
    def process_iq_data(self, iq_data: np.ndarray, sample_rate: float, center_freq: float) -> np.ndarray:
        """
        GPU-accelerated processing of raw IQ data from SDR into RF features
        
        Args:
            iq_data: Complex IQ samples (time_samples,)
            sample_rate: Sampling rate in Hz
            center_freq: Center frequency in GHz
            
        Returns:
            RF features suitable for the NeRF model
        """
        # Convert to CuPy array
        cp_iq_data = cp.asarray(iq_data)
        
        # Apply FFT to get frequency domain representation
        n_samples = len(cp_iq_data)
        fft_result = cp.fft.fftshift(cp.fft.fft(cp_iq_data))
        fft_magnitude = cp.abs(fft_result)
        
        # Calculate frequency bins
        freq_bins = cp.fft.fftshift(cp.fft.fftfreq(n_samples, 1/sample_rate))
        freq_bins = freq_bins + center_freq * 1e9  # Convert center freq to Hz
        
        # Features array to store results
        features = cp.zeros(self.feature_dim, dtype=cp.float32)
        feature_idx = 0
        
        # Process each frequency band using the CUDA kernel
        for band_start, band_end in self.frequency_bands:
            # Convert band frequencies to Hz
            band_start_hz = band_start * 1e9
            band_end_hz = band_end * 1e9
            
            # Find indices corresponding to this band
            band_indices = cp.where((freq_bins >= band_start_hz) & (freq_bins <= band_end_hz))[0]
            
            if len(band_indices) > 0:
                # Extract band data
                band_magnitude = fft_magnitude[band_indices]
                
                # Use CuPy's optimized operations for basic stats
                features[feature_idx] = cp.mean(band_magnitude)     # Average power
                features[feature_idx+1] = cp.max(band_magnitude)    # Peak power
                features[feature_idx+2] = cp.std(band_magnitude)    # Spectral variance
                features[feature_idx+3] = cp.sum(band_magnitude)    # Total energy
            
            feature_idx += 4
            if feature_idx >= self.feature_dim:
                break
                
        # Ensure we have exactly feature_dim features
        features = features[:self.feature_dim]
        if len(features) < self.feature_dim:
            padding = cp.zeros(self.feature_dim - len(features), dtype=cp.float32)
            features = cp.concatenate([features, padding])
            
        return cp.asnumpy(features)
    
    def apply_kalman_filter(self, positions: np.ndarray, signal_strengths: np.ndarray) -> np.ndarray:
        """
        Apply GPU-accelerated Kalman filtering to smooth position and signal data
        
        Args:
            positions: Array of spatial positions (N, 3)
            signal_strengths: Array of signal strengths (N,)
            
        Returns:
            Filtered positions
        """
        # Convert inputs to CuPy arrays
        cp_positions = cp.asarray(positions)
        cp_signal_strengths = cp.asarray(signal_strengths)
        
        N = cp_positions.shape[0]
        filtered_positions = cp.zeros_like(cp_positions)
        states = cp.zeros((N, 6), dtype=cp.float32)  # x, y, z, vx, vy, vz
        
        # Initialize state with first position and zero velocity
        states[0, :3] = cp_positions[0]
        P = self.P.copy()
        
        for i in range(1, N):
            # Predict step
            x_pred = self.A @ states[i-1]
            P_pred = self.A @ P @ self.A.T + self.Q
            
            # Weight measurements by signal strength (normalized)
            signal_weight = cp.clip(cp_signal_strengths[i] / cp.max(cp_signal_strengths), 0.1, 1.0)
            R_weighted = self.R / signal_weight
            
            # Update step
            S = self.H @ P_pred @ self.H.T + R_weighted
            K = P_pred @ self.H.T @ cp.linalg.inv(S)
            
            states[i] = x_pred + K @ (cp_positions[i] - self.H @ x_pred)
            P = (cp.eye(6) - K @ self.H) @ P_pred
            
            # Store filtered positions
            filtered_positions[i] = states[i, :3]
            
        return cp.asnumpy(filtered_positions)
    
    def create_rf_grid(
        self, 
        positions: np.ndarray,          # (N, 3) position measurements
        rf_features: np.ndarray,        # (N, feature_dim) RF features at each position
        bounds: Tuple[np.ndarray, np.ndarray] = None  # Optional spatial bounds
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create a 3D grid of RF features by interpolating measured data using GPU acceleration
        
        Args:
            positions: Spatial positions of measurements (N, 3)
            rf_features: RF features at each position (N, feature_dim)
            bounds: Optional (min_bounds, max_bounds) for the spatial grid
            
        Returns:
            (grid_coordinates, grid_features)
        """
        # Convert inputs to CuPy arrays
        cp_positions = cp.asarray(positions)
        cp_features = cp.asarray(rf_features)
        
        # Determine spatial bounds if not provided
        if bounds is None:
            min_bounds = cp.min(cp_positions, axis=0) - 0.1  # Add some margin
            max_bounds = cp.max(cp_positions, axis=0) + 0.1
        else:
            min_bounds, max_bounds = cp.asarray(bounds[0]), cp.asarray(bounds[1])
            
        # Create regular grid coordinates
        x = cp.linspace(min_bounds[0], max_bounds[0], self.spatial_resolution[0])
        y = cp.linspace(min_bounds[1], max_bounds[1], self.spatial_resolution[1])
        z = cp.linspace(min_bounds[2], max_bounds[2], self.spatial_resolution[2])
        
        # Create meshgrid
        X, Y, Z = cp.meshgrid(x, y, z, indexing='ij')
        grid_coords = cp.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=1)
        
        # Create output grid features array
        grid_features = cp.zeros((grid_coords.shape[0], self.feature_dim), dtype=cp.float32)
        
        # For grid interpolation, we'll use a GPU-efficient distance-based approach
        # This is a simplified inverse distance weighting interpolation
        for i in range(self.feature_dim):
            feature_values = cp_features[:, i]
            
            # Calculate inverse distances to all points (using broadcasting)
            # Shape: (grid_points, sample_points)
            diff = grid_coords[:, cp.newaxis, :] - cp_positions[cp.newaxis, :, :]
            squared_distances = cp.sum(diff**2, axis=2)
            
            # Avoid division by zero
            squared_distances = cp.maximum(squared_distances, 1e-10)
            
            # Calculate weights (inverse distance squared)
            weights = 1.0 / squared_distances
            
            # Normalize weights
            weights_sum = cp.sum(weights, axis=1, keepdims=True)
            normalized_weights = weights / weights_sum
            
            # Interpolate feature values
            grid_features[:, i] = cp.sum(normalized_weights * feature_values[cp.newaxis, :], axis=1)
        
        return cp.asnumpy(grid_coords), cp.asnumpy(grid_features)

    def to_torch_tensor(self, array, device):
        """Convert CuPy array or NumPy array to PyTorch tensor on specified device"""
        if isinstance(array, cp.ndarray):
            array = cp.asnumpy(array)
        return torch.tensor(array, device=device)
    
    def analyze_algorithmic_manipulation(self, 
                                       iq_data: np.ndarray, 
                                       network_traffic: Optional[Dict] = None,
                                       sample_rate: float = 2.4e6, 
                                       center_freq: float = 2.4) -> Dict:
        """
        Integrated approach to detect algorithmic manipulation in both RF and network domains,
        designed to work with Gemini and Shodan API implementations.
        
        Args:
            iq_data: Raw IQ samples from SDR
            network_traffic: Optional captured network traffic data
            sample_rate: Sampling rate in Hz
            center_freq: Center frequency in GHz
            
        Returns:
            Analysis of potential algorithmic manipulation
        """
        # Process RF data using CUDA acceleration
        rf_features = self.process_iq_data(iq_data, sample_rate, center_freq)
        
        # Extract key frequency components that might indicate algorithmic patterns
        algorithm_indicators = self._extract_algorithm_indicators(rf_features)
        
        # If no network traffic is provided, we can still analyze based on RF alone
        if network_traffic is None:
            return {
                'rf_analysis': algorithm_indicators,
                'risk_score': self._calculate_rf_risk_score(algorithm_indicators),
                'recommendation': "For complete analysis, provide network traffic data"
            }
            
        # Check if Gemini API integration is available (imported from sister modules)
        gemini_available = self._check_gemini_available()
        shodan_available = self._check_shodan_available()
        
        result = {
            'rf_analysis': algorithm_indicators,
            'network_analysis': self._analyze_network_traffic(network_traffic),
            'timestamp': time.time()
        }
        
        # If Gemini API is available, enhance with AI analysis
        if gemini_available:
            try:
                from utils.gemini_rf_analyzer import GeminiRFAnalyzer
                gemini_analyzer = GeminiRFAnalyzer()
                
                result['ai_analysis'] = gemini_analyzer.analyze_manipulation(
                    rf_features=rf_features,
                    network_traffic=network_traffic,
                    algorithm_indicators=algorithm_indicators
                )
            except ImportError:
                result['ai_analysis'] = "Gemini API module not found"
        
        # If Shodan API is available, add infrastructure intelligence
        if shodan_available:
            try:
                from utils.shodan_integration import ShodanRFIntegration
                shodan = ShodanRFIntegration()
                
                if 'destination_ips' in network_traffic:
                    result['infrastructure'] = shodan.analyze_infrastructure(
                        network_traffic['destination_ips']
                    )
                    
                    # Check for ByteDance or similar algorithm providers
                    result['algorithm_attribution'] = shodan.identify_algorithm_providers(
                        result['infrastructure']
                    )
            except ImportError:
                result['infrastructure'] = "Shodan API module not found"
        
        # Calculate final risk score
        result['risk_score'] = self._calculate_combined_risk_score(result)
        result['recommendations'] = self._generate_recommendations(result)
        
        return result
        
    def _extract_algorithm_indicators(self, rf_features: np.ndarray) -> Dict:
        """Extract indicators of algorithmic patterns from RF features"""
        # Pattern 1: Regular transmission bursts indicating algorithmic updates
        # Pattern 2: Asymmetric data flows indicating content recommendation algorithms
        # Pattern 3: Signal characteristics matching known algorithm providers
        
        indicators = {
            'regular_bursts': self._detect_regular_bursts(rf_features),
            'asymmetric_flows': self._detect_asymmetric_flows(rf_features),
            'known_signatures': self._match_known_signatures(rf_features)
        }
        
        return indicators
        
    def _detect_regular_bursts(self, rf_features: np.ndarray) -> float:
        """Detect regular transmission bursts indicating algorithmic updates"""
        # Simple implementation - to be enhanced with actual algorithm
        return float(np.std(rf_features) > 0.5)
        
    def _detect_asymmetric_flows(self, rf_features: np.ndarray) -> float:
        """Detect asymmetric data flows indicating content recommendation"""
        # Implementation would analyze download vs upload patterns
        return 0.7  # Placeholder
        
    def _match_known_signatures(self, rf_features: np.ndarray) -> List[Dict]:
        """Match RF features against known algorithm provider signatures"""
        # Would compare against a database of known signatures
        return [{'provider': 'unknown', 'confidence': 0.5}]
        
    def _analyze_network_traffic(self, network_traffic: Dict) -> Dict:
        """Analyze network traffic for algorithmic manipulation indicators"""
        # Basic implementation - would be enhanced with actual algorithm
        return {
            'content_delivery_patterns': {},
            'interaction_timing': {},
            'engagement_metrics': {}
        }
        
    def _calculate_rf_risk_score(self, algorithm_indicators: Dict) -> float:
        """Calculate risk score based on RF indicators only"""
        # Simple scoring algorithm
        score = 0.0
        if algorithm_indicators['regular_bursts'] > 0.5:
            score += 0.3
        if algorithm_indicators['asymmetric_flows'] > 0.5:
            score += 0.4
        # Add more indicators as needed
        return min(score, 1.0)
        
    def _calculate_combined_risk_score(self, result: Dict) -> float:
        """Calculate combined risk score using all available data"""
        # More sophisticated algorithm using all available signals
        score = self._calculate_rf_risk_score(result['rf_analysis'])
        
        # Add contribution from AI analysis if available
        if 'ai_analysis' in result and isinstance(result['ai_analysis'], dict):
            if 'risk_score' in result['ai_analysis']:
                score = 0.6 * score + 0.4 * result['ai_analysis']['risk_score']
                
        # Add contribution from infrastructure analysis if available
        if 'infrastructure' in result and isinstance(result['infrastructure'], dict):
            if 'known_manipulation_providers' in result['infrastructure']:
                if result['infrastructure']['known_manipulation_providers']:
                    score = max(score, 0.8)  # High risk if known providers are detected
                    
        return min(score, 1.0)
        
    def _generate_recommendations(self, result: Dict) -> List[str]:
        """Generate recommendations based on analysis results"""
        recommendations = []
        
        risk_score = result.get('risk_score', 0)
        
        if risk_score > 0.8:
            recommendations.append("CRITICAL: High confidence of algorithmic manipulation detected")
            recommendations.append("Recommend immediate traffic filtering and user notification")
        elif risk_score > 0.5:
            recommendations.append("WARNING: Moderate indicators of algorithmic manipulation")
            recommendations.append("Monitor traffic patterns and check for asymmetric content delivery")
        else:
            recommendations.append("LOW RISK: No strong indicators of algorithmic manipulation")
            
        # Add specific recommendations based on available data
        if 'infrastructure' in result and isinstance(result['infrastructure'], dict):
            if result['infrastructure'].get('high_risk_regions', False):
                recommendations.append("Traffic is routing through high-risk regions")
                
        return recommendations
        
    def _check_gemini_available(self) -> bool:
        """Check if Gemini API integration is available"""
        try:
            from utils.gemini_rf_analyzer import GeminiRFAnalyzer
            return True
        except ImportError:
            return False
            
    def _check_shodan_available(self) -> bool:
        """Check if Shodan API integration is available"""
        try:
            from utils.shodan_integration import ShodanRFIntegration
            return True
        except ImportError:
            return False