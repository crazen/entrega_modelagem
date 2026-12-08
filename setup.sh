#!/usr/bin/env bash
# Instalação em Linux/macOS/Google Colab.
set -e
pip install -q -r requirements.txt
pip uninstall -y -q opencv-python opencv-python-headless || true
pip install -q --force-reinstall --no-deps "opencv-contrib-python>=4.8,<5"
python -c "import cv2, ultralytics, torch; print('OpenCV', cv2.__version__, 'superres:', hasattr(cv2, 'dnn_superres'), '| CUDA:', torch.cuda.is_available())"
