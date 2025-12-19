export http_proxy=http://'galbot:sK0aZ5bZ9v'@10.119.176.202:3128
export https_proxy=http://'galbot:sK0aZ5bZ9v'@10.119.176.202:3128
apt update
apt install -y ffmpeg

export NODES=1 GPUS_PER_NODE=8 MASTER_ADDR=127.0.0.1 MASTER_PORT=9269 PER_DEVICE_BATCH_SIZE=16 
export GRASP_CATEGORY_SPLIT=seen-15 BBOX_CATEGORY_SPLIT=seen-15
export PYTHONPATH=$PYTHONPATH:/mnt/afs/fanxianzhe/spatialvla
export WANDB_API_KEY="b3aae75a6a8394afed0b7a95ea1fe3c4c5903f5f"
export GX_REGISTER=sim_data_gen.franka.register.GRASPVLA_REGISTER 
export GX_STORAGE_PATH=/mnt/afs/fanxianzhe/galbot_vla/storage

export HOME=/mnt/afs/fanxianzhe
sed -i 's/\/root/\/mnt\/afs\/fanxianzhe/g' /etc/passwd
source $HOME/.bashrc

ENV_DIR=galbotvla_env
conda activate $ENV_DIR
cd /mnt/afs/fanxianzhe/spatialvla
bash scripts/spatialvla_4b_finetune/finetune_full.sh

sleep inf