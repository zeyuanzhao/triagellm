apt update
apt install build-essential -y
apt install git -y
apt install git-lfs -y
apt install wget -y
git config --global --add safe.directory /workspace
git lfs install
conda update conda -y
conda config --add channels defaults
conda init
source ~/.bashrc
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/13.0.0/local_installers/cuda-repo-ubuntu2204-13-0-local_13.0.0-580.65.06-1_amd64.deb
dpkg -i cuda-repo-ubuntu2204-13-0-local_13.0.0-580.65.06-1_amd64.deb
cp /var/cuda-repo-ubuntu2204-13-0-local/cuda-*-keyring.gpg /usr/share/keyrings/
apt-get update
apt-get -y install cuda-toolkit-13-0
conda install -c conda-forge faiss-gpu
conda install -c pytorch -c nvidia faiss-gpu=1.11.0
pip install -U "transformers==4.55.0" "peft==0.17.0" "trl==0.20.0" accelerate "triton==3.4" kernels trackio sentence-transformers dotenv datasets openai torch torchvision torchaudio torchelastic
pip install ipywidgets
pip install packaging ninja
pip install flash-attn --no-build-isolation
