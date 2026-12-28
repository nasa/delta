# Copyright © 2020, United States Government, as represented by the
# Administrator of the National Aeronautics and Space Administration.
# All rights reserved.
#
# The DELTA (Deep Earth Learning, Tools, and Analysis) platform is
# licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


#pylint:disable=redefined-outer-name
"""
Test utility functions.
"""
import io
import os
import tarfile

import pytest

from delta.imagery import utilities

def make_tar(path, *members):
    with tarfile.TarFile(path, 'w') as tf:
        for (name, link) in members:
            info = tarfile.TarInfo(name)
            if link is None:
                info.size = 4
                tf.addfile(info, io.BytesIO(b'data'))
            else:
                info.type = tarfile.SYMTYPE
                info.linkname = link
                tf.addfile(info)

def test_unpack_tar(tmp_path):
    tar_path = str(tmp_path / 'scene.tar')
    make_tar(tar_path, ('scene_MTL.txt', None), ('./bands/B1.TIF', None))

    folder = tmp_path / 'cache' / 'scene'
    utilities.unpack_to_folder(tar_path, str(folder))

    assert (folder / 'scene_MTL.txt').read_text() == 'data'
    assert (folder / 'bands' / 'B1.TIF').read_text() == 'data'

@pytest.mark.parametrize('members', [
    [('../../outside.txt', None)],
    [('ABSOLUTE', None)],
    [('link', '../..'), ('link/outside.txt', None)],
])
def test_unpack_unsafe_tar(tmp_path, members):
    outside = tmp_path / 'outside.txt'
    members = [(str(outside) if name == 'ABSOLUTE' else name, link) for (name, link) in members]
    tar_path = str(tmp_path / 'scene.tar')
    make_tar(tar_path, *members)

    folder = tmp_path / 'cache' / 'scene'
    with pytest.raises(RuntimeError, match='Unsafe entry'):
        utilities.unpack_to_folder(tar_path, str(folder))

    assert not outside.exists()
    assert not os.path.exists(str(folder))
