//! mudcrab: runs the end of a render frame (finish, submit, present) on its own thread.
//!
//! The render world goes back to the main world as soon as a frame is recorded, so extraction
//! overlaps the driver's work. [`FrameTail::join`] runs before the next frame uses the queue.
use super::RenderQueue;
use crate::render_resource::SurfaceTexture;
use bevy_ecs::resource::Resource;
use std::sync::{
    Mutex, OnceLock,
    mpsc::{Receiver, Sender, channel},
};
use wgpu::CommandBuffer;

type Step = Box<dyn FnOnce() + Send>;

struct Job {
    queue: RenderQueue,
    buffers: Box<dyn FnOnce() -> Vec<CommandBuffer> + Send>,
    after_submit: Vec<Step>,
    present: Vec<SurfaceTexture>,
}

struct Worker {
    jobs: Sender<Job>,
    done: Receiver<()>,
}

/// The frame end that may still be running, and what the current frame adds to it.
#[derive(Resource, Default)]
pub struct FrameTail {
    worker: Option<Mutex<Worker>>,
    in_flight: bool,
    /// Whether the frame being recorded hands its end to the worker.
    pub(crate) deferring: bool,
    after_submit: Mutex<Vec<Step>>,
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MUDCRAB_EXP_FRAME_TAIL").is_some())
}

impl FrameTail {
    /// Runs `step` once this frame's commands are submitted: now, unless the end is deferred.
    pub(crate) fn after_submit(&mut self, step: Step) {
        if self.deferring {
            self.after_submit.get_mut().unwrap().push(step);
        } else {
            step();
        }
    }

    pub(crate) fn start(
        &mut self,
        queue: RenderQueue,
        buffers: Box<dyn FnOnce() -> Vec<CommandBuffer> + Send>,
        present: Vec<SurfaceTexture>,
    ) {
        self.join();
        self.deferring = false;
        let after_submit = core::mem::take(self.after_submit.get_mut().unwrap());
        let worker = self.worker.get_or_insert_with(|| {
            let (jobs, incoming) = channel::<Job>();
            let (finished, done) = channel();
            std::thread::Builder::new()
                .name("frame tail".into())
                .spawn(move || {
                    for job in incoming {
                        #[cfg(feature = "trace")]
                        let _span = bevy_log::info_span!("frame_tail").entered();
                        let buffers = (job.buffers)();
                        job.queue.submit(buffers);
                        for step in job.after_submit {
                            step();
                        }
                        for texture in job.present {
                            texture.present();
                        }
                        if finished.send(()).is_err() {
                            break;
                        }
                    }
                })
                .expect("the frame tail thread must start");
            Mutex::new(Worker { jobs, done })
        });
        worker
            .get_mut()
            .unwrap()
            .jobs
            .send(Job {
                queue,
                buffers,
                after_submit,
                present,
            })
            .expect("the frame tail thread stopped");
        self.in_flight = true;
    }

    /// Waits until the previous frame is submitted and presented.
    pub fn join(&mut self) {
        if core::mem::take(&mut self.in_flight)
            && let Some(worker) = &mut self.worker
        {
            #[cfg(feature = "trace")]
            let _span = bevy_log::info_span!("frame_tail_join").entered();
            worker
                .get_mut()
                .unwrap()
                .done
                .recv()
                .expect("the frame tail thread stopped");
        }
    }
}

impl Drop for FrameTail {
    fn drop(&mut self) {
        if core::mem::take(&mut self.in_flight)
            && let Some(worker) = &mut self.worker
            && let Ok(worker) = worker.get_mut()
        {
            let _ = worker.done.recv();
        }
    }
}
