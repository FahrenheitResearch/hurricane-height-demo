# Hurricane Cloud Height Estimation Demo

A proof-of-concept demonstration of using satellite-trained DinoV3 for estimating relative cloud heights in hurricane imagery.

## ⚡ Quick Start

```bash
python height_demo.py
```

## 🌟 What This Does

This demo showcases how DinoV3's satellite-trained features can be used to estimate relative cloud heights in hurricane imagery. It analyzes satellite images using multiple approaches:

1. **Final Layer Features**: Uses the complete DinoV3 feature representation
2. **Multi-Layer Fusion**: Combines features from layers 6, 12, 18, and 23 for richer analysis
3. **Brightness Analysis**: Traditional visible-light brightness as a height proxy

## 🏗️ Model Details

- **Architecture**: DinoV3 ViT-L/16 (24-layer Vision Transformer)
- **Training**: Satellite-pretrained on 493M satellite images
- **Weights**: `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth`
- **Input Resolution**: 896×896 pixels for high-detail analysis
- **Feature Dimensions**: 1024-dimensional embeddings

## 📊 Output

The demo generates a comprehensive visualization showing:
- Original satellite image
- Feature-based height maps using different methods
- 3D surface visualization of estimated heights
- Statistical analysis of hurricane structure

Results are saved as `height_estimation_results.png`.

## ⚠️ Current Limitations & Drawbacks

### 🔴 Major Limitations
1. **RGB Only**: Uses only 3 visible channels instead of the 16+ spectral bands available on GOES satellites
2. **No Ground Truth**: No validation against actual cloud top heights from radar or lidar
3. **Relative Heights**: Provides relative heights, not absolute altitudes in kilometers
4. **Single Image**: No temporal analysis or motion tracking
5. **No Physics**: Lacks meteorological physics constraints or atmospheric modeling

### 🟡 Technical Drawbacks
- **Computational Cost**: Large model requires significant GPU memory
- **Resolution Trade-off**: High resolution (896px) may not capture full storm extent
- **Feature Interpretation**: DinoV3 features weren't explicitly trained for height estimation
- **Limited Validation**: No comparison with operational weather products

### 🟠 Operational Gaps
- **No Real-time Processing**: Not optimized for operational latency requirements
- **Missing Calibration**: No radiometric or atmospheric correction
- **Single Viewpoint**: No multi-angle or stereo analysis
- **Weather Context**: Ignores surrounding atmospheric conditions

## 🎯 Path to Operational Use

### Near-term Improvements
1. **Multi-Spectral Input**: Adapt to use full GOES-16/17 spectral bands
2. **Ground Truth Training**: Train on radar-derived cloud top heights
3. **Temporal Analysis**: Add time-series processing for motion tracking
4. **Physics Integration**: Incorporate atmospheric temperature profiles

### Operational Integration
1. **GOES Data Pipeline**: Real-time processing of mesoscale sectors
2. **Product Generation**: Integration with existing NWS/NOAA workflows
3. **Validation Suite**: Comparison with operational height products
4. **Performance Optimization**: GPU acceleration for sub-minute processing

## 🌍 Meteorological Applications

### Current Research Value
- **Feature Discovery**: Identify subtle cloud structure patterns
- **Pattern Recognition**: Detect recurring hurricane eye wall features
- **Multi-scale Analysis**: Analyze from synoptic to convective scales

### Future Operational Potential
- **Intensity Estimation**: Better hurricane strength assessment
- **Rapid Updates**: High-frequency height analysis for nowcasting
- **Severe Weather**: Overshooting top detection in convective storms
- **Aviation Support**: Cloud top heights for flight planning

## 📋 Requirements

```python
torch>=1.9.0
torchvision>=0.10.0
matplotlib>=3.3.0
pillow>=8.0.0
numpy>=1.19.0
```

## 🏗️ Project Structure

```
hurricane-height-demo/
├── height_demo.py          # Main demonstration script
├── image.png              # Sample hurricane satellite image
├── README.md              # This documentation
└── height_estimation_results.png  # Generated output (after running)
```

## 📚 Technical Background

This demo is based on the DinoV3 paper's satellite training methodology, which showed strong performance on various Earth observation tasks. The satellite-pretrained weights were trained on 493M satellite images, giving the model strong representations for atmospheric and cloud features.

**Key References:**
- DINOv3: https://arxiv.org/abs/2304.07193
- Satellite Training: Meta's satellite-specific pretraining approach

## 🤝 Contributing

This is a research demonstration. For operational meteorology applications, consider:
- Collaborating with NOAA/NWS for ground truth data
- Accessing real-time GOES-16/17 data feeds
- Validating against existing operational products (e.g., GOES cloud top height)

## ⚖️ License

Research/Educational use. Check DinoV3 model licensing for commercial applications.

---

**Note**: This is a proof-of-concept demonstration, not an operational weather product. For actual weather forecasting and warnings, use official NWS/NOAA products.