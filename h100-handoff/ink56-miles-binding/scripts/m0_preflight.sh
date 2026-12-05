#!/bin/bash
# M0 (1 H100, ~10 min): identities and the strict package on SM90, before any GPU-heavy stage.
set -x
cd /root/miles
EXPECT_DIGEST="amd64 sha256:0a106222fae2ac646cbd8ca69b2d883dcd1da866b29d0b322e1bcbbbd8f789fa"
MILES_REV=1e1d3fe833fcd79c072c35149a56937536492559
{
  echo "image_digest $(cat $WORK/runs/h0/image_digest.txt 2>/dev/null)"
  echo "image_digest_expected $EXPECT_DIGEST"
  echo "miles $(git -C /root/miles rev-parse HEAD)"
  echo "miles_expected $MILES_REV"
  echo "miles_status [$(git -C /root/miles status --porcelain -uno | tr '\n' ' ')]"
  echo "sglang $(git -C /sgl-workspace/sglang rev-parse HEAD)"
  echo "sglang_status [$(git -C /sgl-workspace/sglang status --porcelain -uno | tr '\n' ' ')]"
  echo "rlk $(git -c safe.directory=$RLK -C $RLK rev-parse HEAD)"
  echo "rlk_status [$(git -c safe.directory=$RLK -C $RLK status --porcelain -uno | tr '\n' ' ')]"
  echo "rlk_rl_engine_tree $(git -c safe.directory=$RLK -C $RLK rev-parse HEAD:rl_engine)"
  echo "rlk_rl_engine_tree_expected b4e3e8986729e239da2752fff806c89cbab10261"
  echo "rlk_tests_tree $(git -c safe.directory=$RLK -C $RLK rev-parse HEAD:tests)"
  echo "rlk_tests_tree_expected 6d48a9207a85d69bb621451897cf56d4c83c2940"
  python3 -c "import sys,torch,triton;print('python',sys.version.split()[0]);print('torch',torch.__version__);print('triton',triton.__version__);p=torch.cuda.get_device_properties(0);print('gpu',p.name,f'sm{p.major}{p.minor}',p.total_memory>>30,'GiB')"
  echo "ptxas_on_path $(command -v ptxas) $(ptxas --version 2>/dev/null | grep -o 'release [0-9.]*')"
  echo "ptxas_env [$(env | grep -E '^TRITON_PTXAS' | tr '\n' ' ')]"
  (cd $WORK/models/Inkling-2-Mini-bf16 && sha256sum config.json model.safetensors.index.json)
  sha256sum $THIS/reference/b200-rollout0.pt
} > $RUN/identity.txt 2>&1
cat $RUN/identity.txt
( source $THIS/scripts/strict_env.sh strict
  python3 - > $RUN/seam.txt 2>&1 <<'PY'
import miles.backends.torchtitan_utils.config as c
from miles.utils.external_utils.command_utils import common
print("roots", c._MODEL_PACKAGE_ROOTS)
m = c._model_package("inkling2"); print("package", m.__name__)
print("train_env_vars forwards strict env:", getattr(common.train_env_vars, "_rlk_forwarding", False))
from rl_engine.integrations.orchestrators.miles.titan_models.inkling2.strict_layers import strict_available
print("strict package available:", strict_available())
PY
  cat $RUN/seam.txt )
( cd $RLK && python3 -m pytest -q -p no:cacheprovider tests/integrations/orchestrators/miles tests/integrations/inkling2/test_grpo_recipe.py \
    tests/validation/models/inkling2/test_miles_ab_report.py tests/validation/models/inkling2/test_miles_strict_parity.py \
    tests/models/inkling2/test_strict_model.py > $RUN/pytest.log 2>&1; echo "pytest rc=$?" | tee -a $RUN/pytest.log; tail -3 $RUN/pytest.log )
