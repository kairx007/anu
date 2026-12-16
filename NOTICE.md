# Third-party credits

- **FastestDet**, BSD-3-Clause, https://github.com/dog-qiuqiu/FastestDet, commit 50473cd155cb088aa4a99e64ff6a4b3c24fa07e1. Our detector under `web/public/models/tiny/` and `tiny-288/` starts from its released COCO weights and is retrained on person and hand.
- **Ultralytics YOLO11**, AGPL-3.0. YOLO11s added missing person boxes to the dataset. A YOLO11n model we trained is the teacher whose detections are merged into our detector's training labels; its converted files are in `web/models-trained/` and are not deployed. Check the AGPL terms before distributing either model.
- **HaGRID**, a variant of CC BY-SA 4.0 (read the dataset's licence PDF before shipping models trained on it). Its YOLOv10n hand detector added missing hand boxes to COCO images.
- **COCO**, annotations CC BY 4.0; images keep their own Flickr terms.

## FastestDet licence

```
BSD 3-Clause License

Copyright (c) 2022, xuehao.ma
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```
