"""Resolve the known RH56F1 CH340 adapter; never open/probe arbitrary devices."""
from pathlib import Path
import time


def resolve_hand_port(configured,auto_detect=False,wait_s=0):
    from serial.tools.list_ports import comports
    deadline=time.monotonic()+wait_s
    while True:
        ports=list(comports())
        matches={p.device for p in ports if (p.vid,p.pid)==(0x1a86,0x7523)}
        if auto_detect and len(matches)>1:
            raise RuntimeError('检测到多个 CH340 串口 %s，无法确定哪一个是 RH56F1；请配置唯一 by-path 路径并关闭 hand.auto_detect_port。'%sorted(matches))
        if Path(configured).exists():
            return configured
        if auto_detect and len(matches)==1:
            port=matches.pop()
            if Path(port).exists():
                return port
        if time.monotonic()>=deadline:
            listed=', '.join('%s [%04x:%04x]'%(p.device,p.vid or 0,p.pid or 0) for p in ports) or '无串口'
            raise FileNotFoundError('RH56F1 串口不存在：%s；已等待 %g 秒；当前：%s。检查 USB-RS485 转换器/扩展坞供电和接线；若 lsusb 有 1a86:7523 但无 ttyUSB，请检查 ch341 驱动及内核 USB 日志。'%(configured,wait_s,listed))
        time.sleep(.2)
