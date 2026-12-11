//go:build linux

// PATCH(sandbox-test): pooled mount namespaces for Firecracker spawns.
//
// Upstream spawns every FC under `unshare -m`, which copies the ENTIRE host
// mount tree under the global namespace_sem (write) and tears it down via
// put_mnt_ns → namespace_unlock when the FC exits. On a node with a warm slot
// pool the tree holds one /run/netns/* bind mount per slot (~1k mounts), so
// each spawn/teardown pair costs milliseconds of fully-serialized kernel
// work: perf during a 200-burst showed ~29% of SYSTEM cpu spinning in
// mntput_no_expire/namespace_unlock (firecracker exits) plus copy_mnt_ns
// rwsem contention (unshare) — the single-node create ceiling pinned ~140/s.
//
// This pool keeps long-lived mount namespaces pinned by open fds. Each pooled
// ns is created once (unshare + make-rprivate + tmpfs on the sandbox dir) and
// reused across many FC lifetimes: spawn becomes nsenter(setns) — O(1), no
// global lock — and teardown becomes a no-op (the ns is never destroyed while
// pooled). Measured on the node: 200 spawn-shaped ops 50-way concurrent
// 0.94s → 0.08s wall, sys CPU 11.3s → 0.2s.
//
// Enabled with FC_MNTNS_POOL=true (default off = upstream behavior).
// FC_MNTNS_POOL_PREWARM pre-creates N namespaces at first use;
// FC_MNTNS_POOL_MAX caps the idle list (excess releases are closed).

package fc

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"sync"

	"go.uber.org/zap"
	"golang.org/x/sys/unix"

	"github.com/e2b-dev/infra/packages/shared/pkg/logger"
)

type MntNsPool struct {
	mu   sync.Mutex
	free []*os.File
	max  int
	dir  string
}

var (
	mntNsPoolOnce sync.Once
	mntNsPoolInst *MntNsPool
	mntNsPoolOn   bool
	mntNsOnOnce   sync.Once
)

func mntNsEnvBool(key string, def bool) bool {
	if v := os.Getenv(key); v != "" {
		if b, err := strconv.ParseBool(v); err == nil {
			return b
		}
	}

	return def
}

func mntNsEnvInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}

	return def
}

// MntNsPoolEnabled reports whether FC spawns should reuse pooled mount
// namespaces instead of `unshare -m` per process.
func MntNsPoolEnabled() bool {
	mntNsOnOnce.Do(func() {
		mntNsPoolOn = mntNsEnvBool("FC_MNTNS_POOL", false)
	})

	return mntNsPoolOn
}

// GetMntNsPool returns the process-wide pool for the given sandbox dir,
// creating it (and kicking off background prewarm) on first use.
func GetMntNsPool(sandboxDir string) *MntNsPool {
	mntNsPoolOnce.Do(func() {
		mntNsPoolInst = &MntNsPool{
			max: mntNsEnvInt("FC_MNTNS_POOL_MAX", 1024),
			dir: sandboxDir,
		}
		if n := mntNsEnvInt("FC_MNTNS_POOL_PREWARM", 0); n > 0 {
			go mntNsPoolInst.prewarm(n)
		}
	})

	return mntNsPoolInst
}

func (p *MntNsPool) prewarm(n int) {
	for i := 0; i < n; i++ {
		f, err := p.create()
		if err != nil {
			logger.L().Error(context.Background(), "[mntns pool]: prewarm failed", zap.Error(err), zap.Int("created", i))

			return
		}
		p.Release(f)
	}
	logger.L().Info(context.Background(), "[mntns pool]: prewarm complete", zap.Int("count", n))
}

// Acquire returns an exclusive mount-ns fd, creating a fresh namespace when
// the idle list is empty. The caller must Release it exactly once.
func (p *MntNsPool) Acquire() (*os.File, error) {
	p.mu.Lock()
	if n := len(p.free); n > 0 {
		f := p.free[n-1]
		p.free = p.free[:n-1]
		p.mu.Unlock()

		return f, nil
	}
	p.mu.Unlock()

	return p.create()
}

// Release returns an fd to the idle list (or closes it when the list is full,
// which destroys that namespace once no process remains inside it).
func (p *MntNsPool) Release(f *os.File) {
	if f == nil {
		return
	}

	p.mu.Lock()
	if len(p.free) < p.max {
		p.free = append(p.free, f)
		p.mu.Unlock()

		return
	}
	p.mu.Unlock()

	_ = f.Close()
}

// NsPath returns the procfs path nsenter(1) uses to join the namespace while
// the fd is held open by this process.
func NsPath(f *os.File) string {
	return fmt.Sprintf("/proc/%d/fd/%d", os.Getpid(), f.Fd())
}

// PrepareIn enters the pooled namespace on a locked OS thread and lays out the
// per-sandbox view of the sandbox dir: wipe the previous tenant's entries from
// the tmpfs, then (re)create the kernel dir and the rootfs/kernel symlinks.
// Same layout the start script builds in the unshare-per-FC world.
func PrepareIn(ns *os.File, sandboxDir, kernelDir, kernelFile, kernelTarget, rootfsFile, rootfsTarget string) error {
	type result struct {
		err error
	}
	done := make(chan result, 1)

	go func() {
		runtime.LockOSThread()
		restored := false
		defer func() {
			if restored {
				runtime.UnlockOSThread()
			}
		}()

		orig, err := unix.Open("/proc/thread-self/ns/mnt", unix.O_RDONLY|unix.O_CLOEXEC, 0)
		if err != nil {
			restored = true
			done <- result{fmt.Errorf("open original mntns: %w", err)}

			return
		}

		// setns(CLONE_NEWNS) refuses a caller that shares its fs struct with
		// other threads (EINVAL); Go runtime threads share CLONE_FS. Unshare fs
		// on this locked thread first so the join is allowed.
		if err := unix.Unshare(unix.CLONE_FS); err != nil {
			unix.Close(orig)
			restored = true
			done <- result{fmt.Errorf("unshare CLONE_FS: %w", err)}

			return
		}

		if err := unix.Setns(int(ns.Fd()), unix.CLONE_NEWNS); err != nil {
			unix.Close(orig)
			restored = true
			done <- result{fmt.Errorf("setns pooled mntns: %w", err)}

			return
		}

		prepErr := func() error {
			entries, err := os.ReadDir(sandboxDir)
			if err != nil {
				return fmt.Errorf("read sandbox dir: %w", err)
			}
			for _, e := range entries {
				if err := os.RemoveAll(filepath.Join(sandboxDir, e.Name())); err != nil {
					return fmt.Errorf("wipe sandbox dir entry %s: %w", e.Name(), err)
				}
			}

			if err := os.MkdirAll(filepath.Join(sandboxDir, kernelDir), 0o755); err != nil {
				return fmt.Errorf("mkdir kernel dir: %w", err)
			}
			kernelLink := filepath.Join(sandboxDir, kernelDir, kernelFile)
			if err := os.Symlink(kernelTarget, kernelLink); err != nil {
				return fmt.Errorf("symlink kernel: %w", err)
			}
			rootfsLink := filepath.Join(sandboxDir, rootfsFile)
			if err := os.Symlink(rootfsTarget, rootfsLink); err != nil {
				return fmt.Errorf("symlink rootfs: %w", err)
			}

			return nil
		}()

		if err := unix.Setns(orig, unix.CLONE_NEWNS); err != nil {
			// Stranded thread: let the runtime destroy it on goroutine exit.
			unix.Close(orig)
			done <- result{fmt.Errorf("restore mntns: %w", err)}

			return
		}
		unix.Close(orig)
		restored = true

		done <- result{prepErr}
	}()

	return (<-done).err
}

// create unshares a fresh mount namespace on a locked OS thread, mounts the
// sandbox dir tmpfs inside it, pins the namespace with an open fd and restores
// the thread's original namespace.
func (p *MntNsPool) create() (*os.File, error) {
	type result struct {
		f   *os.File
		err error
	}
	done := make(chan result, 1)

	go func() {
		runtime.LockOSThread()
		restored := false
		// If we could not restore the original namespace the thread must never
		// run other goroutines: exiting the goroutine without UnlockOSThread
		// makes the runtime destroy the thread.
		defer func() {
			if restored {
				runtime.UnlockOSThread()
			}
		}()

		orig, err := unix.Open("/proc/thread-self/ns/mnt", unix.O_RDONLY|unix.O_CLOEXEC, 0)
		if err != nil {
			restored = true

			done <- result{nil, fmt.Errorf("open original mntns: %w", err)}

			return
		}

		if err := unix.Unshare(unix.CLONE_NEWNS); err != nil {
			unix.Close(orig)
			restored = true

			done <- result{nil, fmt.Errorf("unshare CLONE_NEWNS: %w", err)}

			return
		}

		setupErr := func() error {
			// Stop propagation so per-sandbox mounts never leak to the host.
			if err := unix.Mount("", "/", "", unix.MS_REC|unix.MS_PRIVATE, ""); err != nil {
				return fmt.Errorf("make-rprivate: %w", err)
			}
			if err := os.MkdirAll(p.dir, 0o755); err != nil {
				return fmt.Errorf("mkdir sandbox dir: %w", err)
			}
			if err := unix.Mount("tmpfs", p.dir, "tmpfs", 0, ""); err != nil {
				return fmt.Errorf("mount tmpfs: %w", err)
			}

			return nil
		}()

		var f *os.File
		if setupErr == nil {
			fd, err := unix.Open("/proc/thread-self/ns/mnt", unix.O_RDONLY|unix.O_CLOEXEC, 0)
			if err != nil {
				setupErr = fmt.Errorf("pin new mntns: %w", err)
			} else {
				f = os.NewFile(uintptr(fd), "mntns-pool")
			}
		}

		if err := unix.Setns(orig, unix.CLONE_NEWNS); err != nil {
			// Cannot restore: the thread is stranded in the new namespace.
			// Let the runtime destroy it when this goroutine exits.
			if f != nil {
				f.Close()
			}
			unix.Close(orig)

			done <- result{nil, fmt.Errorf("restore mntns: %w", err)}

			return
		}
		unix.Close(orig)
		restored = true

		if setupErr != nil {
			if f != nil {
				f.Close()
			}

			done <- result{nil, setupErr}

			return
		}

		done <- result{f, nil}
	}()

	r := <-done

	return r.f, r.err
}
