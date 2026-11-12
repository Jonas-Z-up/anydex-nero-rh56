# python3 collect_inspire_grasp_data.py --checkpoint_path logs/model/checkpoint.tar.18 --robot_ip 192.168.1.101 --use_graspnet_v2 --grasp_type 1
# python3 collect_dh3_grasp_data.py --checkpoint_path logs/model/checkpoint.tar.18 --robot_ip 192.168.2.101 --use_graspnet_v2 --grasp_type 1
python3 collect_allegro_grasp_data.py --checkpoint_path logs/model/checkpoint.tar.18 --robot_ip 192.168.2.101 --use_graspnet_v2 --grasp_type 1 \
"$@"
