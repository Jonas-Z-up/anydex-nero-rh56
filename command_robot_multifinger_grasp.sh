
# python3 robot_inspire.py --checkpoint_path logs/model/checkpoint.tar.18 --robot_ip 192.168.1.102 --use_graspnet_v2 
# python3 robot_dh3.py --checkpoint_path logs/model/checkpoint.tar.18 --robot_ip 192.168.2.101 --use_graspnet_v2  
python3 robot_allegro.py --checkpoint_path logs/model/checkpoint.tar.18 --robot_ip 192.168.2.101 --use_graspnet_v2 \
"$@"
