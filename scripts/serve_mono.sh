export http_proxy=http://'galbot:sK0aZ5bZ9v'@10.119.176.202:3128
export https_proxy=http://'galbot:sK0aZ5bZ9v'@10.119.176.202:3128
apt update
apt install -y libgl1

# MODEL_NAME=2026-01-01/12-54-04_bridge_orig_spatialvla-4b-224-pt_lr2e-5_bs16_node1_gpu8
# MODEL_STEP=240000  # pretrain
MODEL_NAME=2026-01-01/12-54-04_bridge_orig_spatialvla-4b-224-pt_lr2e-5_bs16_node1_gpu8
MODEL_STEP=250000  # real-world finetune

CODE_DIR=/mnt/afs/fanxianzhe/spatialvla
CKPT_DIR=/mnt/afs/fanxianzhe/spatialvla/outputs/spatialvla_4b_finetune
CHECKPOINT=$CKPT_DIR/$MODEL_NAME/checkpoint-$MODEL_STEP
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then
  NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
else
  NUM_GPUS=$(ls /dev | grep -E 'nvidia[0-9]+' | wc -l)
fi

export HF_ENDPOINT=https://hf-mirror.com
export GX_STORAGE_PATH=/mnt/afs/fanxianzhe/galbot_vla/storage
export GX_REGISTER=sim_data_gen.franka.register.GRASPVLA_REGISTER
export PYTHONPATH=$PYTHONPATH:/mnt/afs/fanxianzhe/spatialvla
export SDL_AUDIODRIVER=dummy
export STEREO_ZMQ_SERVER_ADDRESS=tcp://0.0.0.0:6684

cd $CODE_DIR
python3 -u scripts/serve.py --path "$CHECKPOINT" --port 6684 --batch-size 1
sleep inf