set -eu
mkdir -p third_party models/torch_home/hub/checkpoints
git clone --quiet https://github.com/cvg/LightGlue.git third_party/LightGlue
git -C third_party/LightGlue checkout -q 5a650c444718caffc2669dc0094cde908f42dd73
cd models/torch_home/hub/checkpoints
for spec in 'superpoint_v1.pth https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth 52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e' 'superpoint_lightglue_v0-1_arxiv.pth https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth 6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a' 'alexnet-owt-7be5be79.pth https://download.pytorch.org/models/alexnet-owt-7be5be79.pth 7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'; do
    read -r name url hash <<< "$spec"
    curl -fsSL --retry 3 "$url" -o "$name.part"
    echo "$hash  $name.part" | sha256sum -c -
    mv "$name.part" "$name"
done