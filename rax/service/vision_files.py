"""Open workspace files relative to directory descriptors on the Linux host."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import stat
from uuid import uuid4


@contextmanager
def _parent(workspace: Path, path: Path, *, create=False):
    parts = path.relative_to(workspace).parts
    if not parts or '..' in parts:
        raise ValueError('Expected a file inside the workspace')
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open(workspace, flags)
    try:
        for name in parts[:-1]:
            if create:
                try:
                    os.mkdir(name, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd, parts[-1]
    finally:
        os.close(fd)


@contextmanager
def open_image(workspace: Path, path: Path):
    with _parent(workspace, path) as (parent, name):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, 'rb') as image:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError('Expected a regular image file')
            yield image


@contextmanager
def new_output_directory(workspace: Path, path: Path):
    """Reserve a fresh artifact directory. Keep its parent open for cleanup on failure."""
    workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _parent(workspace, path, create=True) as (parent, name):
        os.mkdir(name, mode=0o700, dir_fd=parent)
        try:
            yield
        except BaseException:
            shutil.rmtree(name, dir_fd=parent, ignore_errors=True)
            raise


@contextmanager
def write_output(workspace: Path, path: Path):
    """Publish a complete new file without following or modifying existing links."""
    with _parent(workspace, path, create=True) as (parent, name):
        temp = f'.vision-{uuid4().hex}'
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, 'wb') as output:
                yield output
            os.replace(temp, name, src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            try:
                os.unlink(temp, dir_fd=parent)
            except FileNotFoundError:
                pass


def write_bytes(workspace: Path, path: Path, data: bytes):
    with write_output(workspace, path) as output:
        output.write(data)
