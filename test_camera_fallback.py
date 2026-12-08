from camera import Camera, FramePacket, _UnavailableCamera


def test_unavailable_camera_keeps_kiosk_frame_alive():
    camera = _UnavailableCamera(640, 480, "no camera")
    frame = camera.capture_array()
    assert frame.shape == (480, 640, 3)
    assert int(frame.mean()) > 0


def test_frame_packet_keeps_get_frame_compatibility():
    camera = Camera(width=64, height=48, fps=120)
    camera.open()
    try:
        packet = camera.get_frame_packet()
        assert isinstance(packet, FramePacket)
        assert packet.frame.shape == (48, 64, 3)
        assert packet.sensor_timestamp_ns > 0
        assert camera.get_frame().shape == (48, 64, 3)
    finally:
        camera.close()
