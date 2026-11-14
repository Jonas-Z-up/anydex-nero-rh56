"""Local JSON RPC: Unix socket for camera; private stdio for hardware worker."""
import json
import select
import socket
import subprocess
import time
import uuid


def receive_line(stream,limit=1024*1024):
    line = stream.readline(limit+1)
    if not line or len(line)>limit or not line.endswith(b'\n'):
        raise RuntimeError('RPC closed or malformed message')
    return json.loads(line)


def socket_call(path,operation,timeout=15,**parameters):
    request = dict(id=uuid.uuid4().hex,operation=operation,parameters=parameters)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.settimeout(timeout); client.connect(str(path))
        client.sendall((json.dumps(request,allow_nan=False)+'\n').encode())
        response = receive_line(client.makefile('rb'))
    return unwrap(request,response)


def unwrap(request,response):
    if response.get('id') != request['id']:
        raise RuntimeError('RPC request ID mismatch')
    if not response.get('ok'):
        raise RuntimeError(response.get('error','RPC failed'))
    return response['result']


class WorkerClient:
    def __init__(self,command,timeout=120):
        self.process = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0)
        self.timeout = timeout

    def call(self,operation,**parameters):
        try:
            return self._call(operation,**parameters)
        except KeyboardInterrupt:
            if self.process.poll() is None:
                self.process.send_signal(2)
            raise

    def _call(self,operation,**parameters):
        request = dict(id=uuid.uuid4().hex,operation=operation,parameters=parameters)
        self.process.stdin.write((json.dumps(request,allow_nan=False)+'\n').encode())
        self.process.stdin.flush()
        deadline = time.monotonic()+self.timeout
        result = bytearray()
        while time.monotonic()<deadline:
            ready,_,_ = select.select([self.process.stdout],[],[],min(.2,max(0,deadline-time.monotonic())))
            if ready:
                byte = self.process.stdout.read(1)
                if not byte:
                    raise RuntimeError('Hardware worker exited')
                result.extend(byte)
                if byte == b'\n':
                    return unwrap(request,json.loads(result))
                if len(result)>1024*1024:
                    raise RuntimeError('Oversized worker response')
        self.process.send_signal(2)
        raise TimeoutError('Hardware worker response timeout; interrupt sent')

    def close(self):
        if self.process.poll() is None:
            try:
                self.call('close')
                self.process.wait(timeout=3)
            except Exception:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
