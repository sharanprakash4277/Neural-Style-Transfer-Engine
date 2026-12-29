# Neural Style Transfer Engine

Activity Report — Neural Networks and Deep Learning (22CS73 / 22CSL78),
Sharnbasva University, Kalaburagi. VII Semester, Academic Year 2026–2027.

## Team
- SUNITA B KHASKI – USN: SG23CSE154
- VISHWANATH REDDY – USN: SG23CSE178
- SHARANGOUDA – USN: SG24CSE505
- SUJAL RATHOD – USN: SG24CSE506

## About
Neural Style Transfer (NST) combines the content of one image with the artistic
style of another using a pre-trained VGG19 Convolutional Neural Network.
Content features are taken from deeper layers of the network, while style
features are computed from Gram matrices of feature maps in multiple layers.
A generated image is optimised to match both the content and the style.

## Requirements
- Python 3
- TensorFlow

```bash
pip install tensorflow
```

## Usage
```bash
python neural_style_transfer.py content.jpg style.jpg output.jpg
```

## Files
- `neural_style_transfer.py` — complete NST implementation
- `Neural-Style-Transfer-Engine-Activity-Report.pdf` — activity report
