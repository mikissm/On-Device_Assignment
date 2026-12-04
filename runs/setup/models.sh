set -eu
while ! test -f runs/setup/packages.rc; do sleep 2; done
test "$(cat runs/setup/packages.rc)" = 0
make models
ls -lh models/trt
