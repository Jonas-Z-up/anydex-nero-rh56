"""Preview checks without opening a window or connecting a camera."""
import os
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from camera_stream import check_preview_display, parse_args, preview_image
import camera_stream
from capture_scene import mask_top
from nero.config import load_config


class PreviewChecks(unittest.TestCase):
    def test_snapshot_masks_top_third_in_images_and_scene_without_shifting_intrinsics(self):
        color=np.arange(72,dtype=np.uint8).reshape(6,4,3)
        depth=np.full((6,4),500,dtype=np.uint16);depth[3,1]=0
        original_depth,original_color=depth.copy(),color.copy()
        yy,xx=np.indices(depth.shape)
        vertices=np.stack((xx*.01,yy*.01,np.full_like(xx,.5,dtype=float)),axis=-1).astype(np.float32).reshape(-1,3)
        frames,rs,profile=MagicMock(),MagicMock(),MagicMock()
        intr=SimpleNamespace(width=4,height=6,fx=100,fy=100,ppx=2,ppy=3,model='none',coeffs=[0]*5)
        for frame,data in [(frames.get_depth_frame.return_value,depth),(frames.get_color_frame.return_value,color)]:
            frame.get_data.return_value=data
            frame.get_timestamp.return_value=10
            frame.get_frame_number.return_value=1
            frame.profile.as_video_stream_profile.return_value.intrinsics=intr
        rs.pointcloud.return_value.calculate.return_value.get_vertices.return_value=vertices
        device=profile.get_device.return_value
        device.get_info.return_value='test-camera'
        device.first_depth_sensor.return_value.get_depth_scale.return_value=.001
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'capture'
            meta=camera_stream.save_snapshot(output,frames,rs,cv2,profile,load_config()['camera'],0)
            self.assertEqual(meta['masked_top_rows'],2)
            self.assertTrue(meta['scene_cropped'])
            self.assertEqual(meta['aligned_depth_intrinsics']['ppy'],3)
            saved_depth=np.load(output/'depth.npy')
            np.testing.assert_array_equal(saved_depth[:2],0)
            np.testing.assert_array_equal(saved_depth[2:],original_depth[2:])
            saved_color=cv2.imread(str(output/'color.png'))
            np.testing.assert_array_equal(saved_color[:2],0)
            np.testing.assert_array_equal(saved_color[2:],original_color[2:])
            keep=original_depth>0;keep[:2]=False
            np.testing.assert_array_equal(np.load(output/'scene.npy'),vertices[keep.ravel()])
            np.testing.assert_allclose(np.load(output/'colors.npy'),original_color[:,:,::-1][keep]/255)
            self.assertEqual(meta['point_count'],15)
        np.testing.assert_array_equal(depth,original_depth)
        np.testing.assert_array_equal(color,original_color)
        # A full-size preview has the same top mask on both panels (below labels).
        full=preview_image(np.ones((480,640,3),dtype=np.uint8),np.ones((480,640),dtype=np.uint16),
                           .001,cv2,crop_top_fraction=1/3)
        np.testing.assert_array_equal(full[100],0)

    def test_invalid_crop_fraction_is_rejected(self):
        for fraction in (-.1,1,float('nan')):
            with self.assertRaises(ValueError):
                mask_top(np.ones((6,4)),np.ones((6,4,3)),fraction)

    def test_default_and_headless_options(self):
        self.assertTrue(parse_args([])[1].preview)
        self.assertTrue(parse_args(['--preview'])[1].preview)
        self.assertFalse(parse_args(['--no-preview'])[1].preview)

    def test_depth_display_preserves_capture_buffers(self):
        color=np.full((80,320,3),42,dtype=np.uint8)
        depth=np.zeros((80,320),dtype=np.uint16)
        depth[:,80:160]=750
        depth[:,160:240]=1500
        depth[:,240:]=3000
        original_color,original_depth=color.copy(),depth.copy()
        frame=preview_image(color,depth,.001,cv2)
        self.assertEqual(frame.shape,(80,640,3))
        np.testing.assert_array_equal(color,original_color)
        np.testing.assert_array_equal(depth,original_depth)
        np.testing.assert_array_equal(frame[60,:320],color[60])
        np.testing.assert_array_equal(frame[60,320:400],0)
        mapped=cv2.applyColorMap(np.array([[128,255]],dtype=np.uint8),cv2.COLORMAP_JET)
        np.testing.assert_array_equal(frame[60,440],mapped[0,0])
        np.testing.assert_array_equal(frame[60,520],mapped[0,1])
        np.testing.assert_array_equal(frame[60,600],mapped[0,1])

    def test_invalid_preview_inputs(self):
        color=np.zeros((80,320,3),dtype=np.uint8)
        depth=np.zeros((80,320),dtype=np.uint16)
        with self.assertRaises(ValueError):
            preview_image(color,depth[:40],.001,cv2)
        for scale in (0,-1,float('nan')):
            with self.assertRaises(ValueError):
                preview_image(color,depth,scale,cv2)

    def test_headless_error_explains_option(self):
        with patch('sys.platform','linux'),patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(RuntimeError,'--no-preview'):
                check_preview_display()
        with patch('sys.platform','linux'),patch.dict(os.environ,{'DISPLAY':':0'},clear=True):
            check_preview_display()

    def test_status_reports_live_camera_without_saving_snapshot(self):
        config=load_config();rs=MagicMock();server=MagicMock();client=MagicMock()
        pipe=rs.pipeline.return_value;profile=pipe.start.return_value
        profile.get_device.return_value.get_info.return_value=config['camera']['serial']
        server.accept.return_value=(client,None)
        client.__enter__.return_value=client
        request=dict(id='ready',operation='status',parameters={})
        with tempfile.TemporaryDirectory() as folder:
            config['camera']['socket']=str(Path(folder)/'camera.sock')
            with patch.dict(sys.modules,{'pyrealsense2':rs}),\
                 patch.object(camera_stream.socket,'socket',return_value=server),\
                 patch.object(camera_stream.os,'chmod'),\
                 patch.object(camera_stream.select,'select',side_effect=[([server],[],[]),KeyboardInterrupt]),\
                 patch.object(camera_stream,'receive_line',return_value=request),\
                 patch.object(camera_stream,'save_snapshot') as save:
                with self.assertRaises(KeyboardInterrupt):
                    camera_stream.serve(config,preview=False)
            response=json.loads(client.sendall.call_args.args[0])
            self.assertEqual(response['id'],'ready');self.assertTrue(response['ok'])
            self.assertTrue(response['result']['ready'])
            self.assertEqual(response['result']['serial'],config['camera']['serial'])
            save.assert_not_called();pipe.stop.assert_called_once();server.close.assert_called_once()


if __name__=='__main__':
    unittest.main()
