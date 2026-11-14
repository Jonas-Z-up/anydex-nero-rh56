"""Read-only NERO diagnostics: no enable, motion, hand, camera or limit writes."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nero.config import DEFAULT_CONFIG, ROOT, load_config, resolve_path


def degree_limits(pair):
    lo,hi = map(float,pair)
    if not math.isfinite(lo) or not math.isfinite(hi) or lo>=hi:
        raise ValueError('Missing/invalid angle limits')
    return [math.degrees(lo),math.degrees(hi)]


def model_limits(path):
    """Read explicit ranges in this assembly; do not guess inherited ranges."""
    root=ET.parse(path).getroot()
    compiler=root.find('compiler')
    radians=compiler is not None and compiler.get('angle','degree')=='radian'
    result=[]
    for i in range(1,8):
        joint=root.find(".//worldbody//joint[@name='joint%d']"%i)
        pair=list(map(float,joint.attrib['range'].split()))
        # Use the same validation for both units.
        result.append(degree_limits(pair if radians else map(math.radians,pair)))
    return result


def feedback(robot,max_age):
    result={}
    try:
        sample=robot.get_joint_angles()
        if sample is None:
            raise ValueError('No joint feedback')
        values=list(map(float,sample.msg))
        if len(values)!=7 or not all(map(math.isfinite,values)):
            raise ValueError('Expected seven finite joint angles')
        age=time.time()-sample.timestamp
        result.update(joints_deg=list(map(math.degrees,values)),
                      timestamp=sample.timestamp,age_s=age,fresh=0<=age<=max_age)
    except Exception as exc:
        result.update(joints_deg=None,fresh=False,joints_error=str(exc))
    try:
        sample=robot.get_arm_status()
        result['status']=str(sample.msg) if sample is not None else 'No status feedback'
    except Exception as exc:
        result['status']='Unavailable: '+str(exc)
    try:
        result['enabled']=list(robot.get_joints_enable_status_list())
    except Exception as exc:
        result['enabled_error']=str(exc)
    return result


def collect_report(arm,config):
    """Reads raw feedback even when it is outside program/model limits."""
    robot=arm.robot
    deadline=time.monotonic()+3
    while True:
        initial=feedback(robot,config['arm']['feedback_max_age_s'])
        if initial['fresh'] or time.monotonic()>=deadline:
            break
        time.sleep(.05)
    report=dict(created_at=datetime.now().astimezone().isoformat(),read_only=True,
                firmware=arm.firmware,interface=config['arm']['interface'],
                configured_limits_deg=config['arm']['joint_limits_deg'],
                observe_joints_deg=config['arm']['observe_joints_deg'],
                observation_max_delta_deg=config['arm'].get('observation_max_delta_deg',30),
                initial_feedback=initial,controller_limits=[],errors=[])
    try:
        limits=robot.get_config()['joint_limits']
        report['sdk_limits_deg']=[degree_limits(limits['joint%d'%i]) for i in range(1,8)]
        report['sdk_limits_enabled']=robot.get_joint_limits_enabled()
    except Exception as exc:
        report['errors'].append('SDK limits: '+str(exc))
    try:
        report['model_limits_deg']=model_limits(resolve_path(config['assembly_model']))
    except Exception as exc:
        report['errors'].append('Model limits: '+str(exc))
    for i in range(1,8):
        entry=dict(joint=i,limits_deg=None)
        try:
            sample=robot.get_joint_angle_vel_limits(i,timeout=1.0,min_interval=1.0)
            if sample is None:
                raise ValueError('No controller response (timeout/unsupported)')
            entry.update(limits_deg=degree_limits([sample.msg.min_angle_limit,sample.msg.max_angle_limit]),
                         timestamp=sample.timestamp)
        except Exception as exc:
            entry['error']=str(exc)
        report['controller_limits'].append(entry)
    report['final_feedback']=feedback(robot,config['arm']['feedback_max_age_s'])
    if arm.callback_error:
        report['errors'].append('Driver callback: '+str(arm.callback_error))
    return report


def diagnose(config):
    sys.path[:0]=[str(resolve_path(config['driver_path'])),str(resolve_path(config['sdk_path']))]
    from arm_driver import ArmDriver
    arm=ArmDriver(config['arm']['interface'],config['arm']['bitrate'])
    class Sink:
        def put(self,value):
            pass
    arm._received=Sink()
    try:
        arm.connect()  # Firmware/profile detection and feedback only.
        return collect_report(arm,config)
    finally:
        arm.close()  # Disconnect only; never disable or stop in this read-only tool.


def print_report(report):
    def bounds(pair):
        return '[%7.2f,%7.2f]'%tuple(pair) if pair is not None else '      未读取     '
    print('固件：'+report['firmware'])
    print('SDK 软件限位检查开关（本诊断连接）：%s；SDK 数值不代表控制器实测限位。'%report.get('sdk_limits_enabled','未读取'))
    state=report['final_feedback']
    print('末次关节反馈新鲜：%s；各轴使能：%s'%(state['fresh'],state.get('enabled','未读取')))
    print('关节  当前角度     控制器限位(°)       程序限位(°)        SDK限位(°)        模型限位(°)')
    actual=state['joints_deg'] or [None]*7
    for i,angle in enumerate(actual):
        pairs=[report['controller_limits'][i]['limits_deg'],report['configured_limits_deg'][i],
               report.get('sdk_limits_deg',[None]*7)[i],report.get('model_limits_deg',[None]*7)[i]]
        outside=angle is not None and not pairs[1][0]<=angle<=pairs[1][1]
        print('J%d  %s  %s%s'%(i+1,'%8.2f'%angle if angle is not None else '  未读取',
              '  '.join(bounds(pair) for pair in pairs),'  超出程序限位' if outside else ''))
    print('控制器状态：'+state['status'])
    if not state['fresh']:
        print('关节反馈缺失或过期；此表不能作为当前位置有效依据：'+str(state.get('joints_error',state.get('age_s'))))
    for entry in report['controller_limits']:
        if 'error' in entry:
            print('J%d 控制器限位未读取：%s'%(entry['joint'],entry['error']))
    for error in report['errors']:
        print('读取提示：'+error)
    print('诊断仅供核对；未修改程序/模型/SDK/控制器限位。')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    args=parser.parse_args()
    print('只读诊断：仅连接 NERO 读取固件、角度和限位；不使能、不运动、不连接手和相机。',flush=True)
    try:
        config=load_config(args.config)
        report=diagnose(config)
        report['config_path']=str(args.config.resolve())
        folder=ROOT/'1_own/data/nero_diagnostics'
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
        with path.open('x',encoding='utf-8') as stream:
            json.dump(report,stream,indent=2,ensure_ascii=False,allow_nan=False)
            stream.write('\n')
        print_report(report)
        print('完整诊断已保存：'+str(path))
    except KeyboardInterrupt:
        parser.exit(130,'诊断已中断（只断开通信）。\n')
    except Exception as exc:
        parser.exit(1,'诊断失败：'+str(exc)+'\n')


if __name__=='__main__':
    main()
