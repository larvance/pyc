//! Low-level FFI/OS shim submodule `os_ipc`.

use std::ffi::CString;
use std::io;
use std::ptr;

pub(super) fn create_pipe() -> io::Result<(i32, i32)> {
    let mut fds = [0i32; 2];
    let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((fds[0], fds[1]))
}

pub(super) fn create_socketpair() -> io::Result<(i32, i32)> {
    let mut fds = [0i32; 2];
    let rc = unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_STREAM, 0, fds.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((fds[0], fds[1]))
}

pub(super) fn close_fd(fd: i32) {
    if fd >= 0 {
        unsafe {
            libc::close(fd);
        }
    }
}

pub(super) fn write_all_fd(fd: i32, mut data: &[u8]) -> io::Result<()> {
    while !data.is_empty() {
        let n = unsafe { libc::write(fd, data.as_ptr().cast::<libc::c_void>(), data.len()) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "short write"));
        }
        data = &data[n as usize..];
    }
    Ok(())
}

pub(super) fn read_exact_or_eof(fd: i32, buf: &mut [u8]) -> io::Result<bool> {
    let mut off = 0usize;
    while off < buf.len() {
        let n = unsafe {
            libc::read(
                fd,
                buf[off..].as_mut_ptr().cast::<libc::c_void>(),
                buf.len() - off,
            )
        };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            if off == 0 {
                return Ok(false);
            }
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated IPC frame",
            ));
        }
        off += n as usize;
    }
    Ok(true)
}

pub(super) fn write_frame(fd: i32, payload: &[u8]) -> io::Result<()> {
    let len_bytes = (payload.len() as u32).to_le_bytes();
    write_all_fd(fd, &len_bytes)?;
    write_all_fd(fd, payload)
}

pub(super) fn read_frame(fd: i32) -> io::Result<Option<Vec<u8>>> {
    let mut hdr = [0u8; 4];
    if !read_exact_or_eof(fd, &mut hdr)? {
        return Ok(None);
    }
    let len = u32::from_le_bytes(hdr) as usize;
    let mut buf = vec![0u8; len];
    if len > 0 && !read_exact_or_eof(fd, &mut buf)? {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "EOF mid IPC frame",
        ));
    }
    Ok(Some(buf))
}

pub(super) fn poll_readable(fd: i32, timeout_ms: i32) -> bool {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return false;
        }
        return rc > 0 && (pfd.revents & (libc::POLLIN | libc::POLLHUP)) != 0;
    }
}

pub(super) fn flush_stdio() {
    unsafe {
        libc::fflush(ptr::null_mut());
    }
}

pub(super) fn fork_process() -> io::Result<i32> {
    flush_stdio();
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(pid)
}

pub(super) fn exit_child(code: i32) -> ! {
    flush_stdio();
    unsafe {
        libc::_exit(code);
    }
}

pub(super) fn waitpid_blocking(pid: i32) -> Option<i32> {
    let mut status: i32 = 0;
    loop {
        let rc = unsafe { libc::waitpid(pid, &mut status, 0) };
        if rc < 0 {
            if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return None;
        }
        return Some(decode_wait_status(status));
    }
}

pub(super) fn waitpid_nonblocking(pid: i32) -> Option<i32> {
    let mut status: i32 = 0;
    let rc = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
    if rc > 0 {
        Some(decode_wait_status(status))
    } else {
        None
    }
}

fn decode_wait_status(status: i32) -> i32 {
    if libc::WIFEXITED(status) {
        libc::WEXITSTATUS(status)
    } else if libc::WIFSIGNALED(status) {
        -libc::WTERMSIG(status)
    } else {
        0
    }
}

pub(super) fn kill_pid(pid: i32, sig: i32) {
    if pid > 0 {
        unsafe {
            libc::kill(pid, sig);
        }
    }
}

pub(super) fn current_pid() -> i32 {
    unsafe { libc::getpid() }
}

/// Cross-process shared memory region backed by `MAP_SHARED` `mmap` (anonymous or POSIX `shm_open`).
pub(super) struct SharedRegion {
    ptr: *mut u8,
    len: usize,
    shm_name: Option<String>,
}

unsafe impl Send for SharedRegion {}
unsafe impl Sync for SharedRegion {}

impl SharedRegion {
    pub(super) fn new_anonymous(len: usize) -> io::Result<Self> {
        let alloc_len = len.max(1);
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                alloc_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            ptr: p.cast::<u8>(),
            len: alloc_len,
            shm_name: None,
        })
    }

    pub(super) fn open_posix_shm(name: &str, create: bool, size: usize) -> io::Result<Self> {
        let full_name = if name.starts_with('/') {
            name.to_owned()
        } else {
            format!("/{name}")
        };
        let cname = CString::new(full_name.as_str())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in shm name"))?;
        let flags = if create {
            libc::O_CREAT | libc::O_EXCL | libc::O_RDWR
        } else {
            libc::O_RDWR
        };
        let fd = unsafe { libc::shm_open(cname.as_ptr(), flags, 0o600) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let map_len = if create {
            let sz = size.max(1);
            if unsafe { libc::ftruncate(fd, sz as libc::off_t) } != 0 {
                let err = io::Error::last_os_error();
                close_fd(fd);
                unsafe {
                    libc::shm_unlink(cname.as_ptr());
                }
                return Err(err);
            }
            sz
        } else {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd, &mut st) } != 0 {
                let err = io::Error::last_os_error();
                close_fd(fd);
                return Err(err);
            }
            (st.st_size.max(1)) as usize
        };
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        close_fd(fd);
        if p == libc::MAP_FAILED {
            let err = io::Error::last_os_error();
            if create {
                unsafe {
                    libc::shm_unlink(cname.as_ptr());
                }
            }
            return Err(err);
        }
        Ok(Self {
            ptr: p.cast::<u8>(),
            len: map_len,
            shm_name: Some(full_name),
        })
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn read_bytes(&self, offset: usize, out: &mut [u8]) -> bool {
        if self.ptr.is_null() || offset.saturating_add(out.len()) > self.len {
            return false;
        }
        unsafe {
            ptr::copy_nonoverlapping(self.ptr.add(offset), out.as_mut_ptr(), out.len());
        }
        true
    }

    pub(super) fn write_bytes(&self, offset: usize, src: &[u8]) -> bool {
        if self.ptr.is_null() || offset.saturating_add(src.len()) > self.len {
            return false;
        }
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
        }
        true
    }

    pub(super) fn close(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                libc::munmap(self.ptr.cast::<libc::c_void>(), self.len);
            }
            self.ptr = ptr::null_mut();
        }
    }

    pub(super) fn unlink(&self) -> io::Result<()> {
        if let Some(ref nm) = self.shm_name {
            let cname = CString::new(nm.as_str())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in shm name"))?;
            let rc = unsafe { libc::shm_unlink(cname.as_ptr()) };
            if rc != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

impl Drop for SharedRegion {
    fn drop(&mut self) {
        self.close();
    }
}
