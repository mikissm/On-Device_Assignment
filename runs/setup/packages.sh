set -eu
python -m pip freeze | grep -Ei '^(torch|torchvision|numpy|opencv-python(-headless)?)==' > runs/setup/preinstalled-constraints.txt
python -m pip install --constraint runs/setup/preinstalled-constraints.txt scipy scikit-image lpips kornia matplotlib
python -c 'import torch, torchvision, cv2, scipy, skimage, kornia, lpips; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), flush=True)'
