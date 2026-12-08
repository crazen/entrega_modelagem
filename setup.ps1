# Cria o ambiente virtual e instala as dependências (Windows / PowerShell).
# Uso:  powershell -ExecutionPolicy Bypass -File setup.ps1        (CPU)
#       powershell -ExecutionPolicy Bypass -File setup.ps1 -Cuda  (GPU NVIDIA)
param([switch]$Cuda)
$ErrorActionPreference = "Stop"
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
if ($Cuda) {
    & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
} else {
    & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
}
& $py -m pip install -r requirements.txt
# o ultralytics instala opencv-python; trocamos pelo contrib (tem dnn_superres)
& $py -m pip uninstall -y opencv-python opencv-python-headless
& $py -m pip install --force-reinstall --no-deps "opencv-contrib-python>=4.8,<5"
& $py -c "import cv2, ultralytics, torch; print('OpenCV', cv2.__version__, 'superres:', hasattr(cv2, 'dnn_superres')); print('Ultralytics', ultralytics.__version__, '| torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
Write-Host "`nPronto. Ative com:  .\.venv\Scripts\Activate.ps1"
