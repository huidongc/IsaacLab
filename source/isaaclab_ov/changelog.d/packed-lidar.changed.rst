* **Breaking:** Changed ``OVRTXLidarCfg.include_invalid_points`` to default to ``False``, matching
  the OvRTX sensor schema. Hits are now packed at the start of each environment's row in scan order.
  Set ``include_invalid_points=True`` to preserve ray indices for range images and other ray-aligned consumers.
