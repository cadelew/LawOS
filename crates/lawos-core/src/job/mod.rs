//! Inference-job lifecycle and transition rules.
//!
//! This module contains no clocks, persistence, transport, scheduler, or worker
//! code. Callers apply a [`JobEvent`] and receive a [`StateChange`] that can be
//! written to an audit sink by the application layer.

use std::fmt;

use thiserror::Error;

/// A daemon-assigned inference-job identifier.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct JobId(u64);

impl JobId {
    /// Creates an identifier from its wire/storage representation.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Returns the wire/storage representation.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// The authoritative lifecycle state of an inference job.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JobState {
    /// The daemon accepted the request and assigned an ID.
    Created,
    /// The scheduler admitted the job to its queue.
    Queued,
    /// A worker is executing the job.
    Running,
    /// The worker finished successfully.
    Completed,
    /// The user cancelled the job while it was queued or running.
    Cancelled,
    /// The worker failed while executing the job.
    Failed,
}

impl JobState {
    /// Returns whether no further transition is legal.
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }
}

impl fmt::Display for JobState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Created => "created",
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        };
        formatter.write_str(name)
    }
}

/// An occurrence that asks the state machine to advance a job.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JobEvent {
    /// The scheduler queues a newly created job.
    Queue,
    /// A worker starts a queued job.
    Start,
    /// A running worker finishes successfully.
    Complete,
    /// The user requests cancellation.
    Cancel,
    /// A running worker reports an unrecoverable failure.
    Fail,
}

impl fmt::Display for JobEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Queue => "queue",
            Self::Start => "start",
            Self::Complete => "complete",
            Self::Cancel => "cancel",
            Self::Fail => "fail",
        };
        formatter.write_str(name)
    }
}

/// One accepted state transition, suitable for an application audit record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StateChange {
    /// The affected job.
    pub job_id: JobId,
    /// State before the event was applied.
    pub from: JobState,
    /// The event that caused the transition.
    pub event: JobEvent,
    /// State after the event was applied.
    pub to: JobState,
}

/// A lifecycle rule rejected an attempted transition.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[error("cannot apply {event} to job in {state} state")]
pub struct TransitionError {
    /// State in which the event was attempted.
    pub state: JobState,
    /// Rejected event.
    pub event: JobEvent,
}

/// An inference job and its current authoritative state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Job {
    id: JobId,
    state: JobState,
}

impl Job {
    /// Creates a job in [`JobState::Created`].
    #[must_use]
    pub const fn new(id: JobId) -> Self {
        Self {
            id,
            state: JobState::Created,
        }
    }

    /// Returns the daemon-assigned identifier.
    #[must_use]
    pub const fn id(&self) -> JobId {
        self.id
    }

    /// Returns the current lifecycle state.
    #[must_use]
    pub const fn state(&self) -> JobState {
        self.state
    }

    /// Applies an event atomically and describes the accepted state change.
    ///
    /// On error the job remains unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`TransitionError`] when `event` is not legal in the current
    /// state.
    pub fn apply(&mut self, event: JobEvent) -> Result<StateChange, TransitionError> {
        let from = self.state;
        let to = match (from, event) {
            (JobState::Created, JobEvent::Queue) => JobState::Queued,
            (JobState::Queued, JobEvent::Start) => JobState::Running,
            (JobState::Queued | JobState::Running, JobEvent::Cancel) => JobState::Cancelled,
            (JobState::Running, JobEvent::Complete) => JobState::Completed,
            (JobState::Queued | JobState::Running, JobEvent::Fail) => JobState::Failed,
            _ => return Err(TransitionError { state: from, event }),
        };

        self.state = to;
        Ok(StateChange {
            job_id: self.id,
            from,
            event,
            to,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Job, JobEvent, JobId, JobState, TransitionError};

    #[test]
    fn success_follows_the_complete_lifecycle() {
        let mut job = Job::new(JobId::new(7));

        for (event, expected) in [
            (JobEvent::Queue, JobState::Queued),
            (JobEvent::Start, JobState::Running),
            (JobEvent::Complete, JobState::Completed),
        ] {
            let change = job.apply(event).expect("transition should be legal");
            assert_eq!(change.to, expected);
            assert_eq!(job.state(), expected);
        }
        assert!(job.state().is_terminal());
    }

    #[test]
    fn cancellation_is_legal_while_queued_or_running() {
        let mut queued = Job::new(JobId::new(1));
        queued.apply(JobEvent::Queue).expect("queue");
        queued.apply(JobEvent::Cancel).expect("cancel queued job");
        assert_eq!(queued.state(), JobState::Cancelled);

        let mut running = Job::new(JobId::new(2));
        running.apply(JobEvent::Queue).expect("queue");
        running.apply(JobEvent::Start).expect("start");
        running.apply(JobEvent::Cancel).expect("cancel running job");
        assert_eq!(running.state(), JobState::Cancelled);
    }

    #[test]
    fn invalid_transition_does_not_mutate_the_job() {
        let mut job = Job::new(JobId::new(3));

        assert_eq!(
            job.apply(JobEvent::Complete),
            Err(TransitionError {
                state: JobState::Created,
                event: JobEvent::Complete,
            })
        );
        assert_eq!(job.state(), JobState::Created);

        job.apply(JobEvent::Queue).expect("queue");
        job.apply(JobEvent::Start).expect("start");
        job.apply(JobEvent::Complete).expect("complete");
        assert!(job.apply(JobEvent::Cancel).is_err());
        assert_eq!(job.state(), JobState::Completed);
    }

    #[test]
    fn worker_failure_is_a_clean_terminal_state() {
        let mut job = Job::new(JobId::new(4));
        job.apply(JobEvent::Queue).expect("queue");
        job.apply(JobEvent::Start).expect("start");

        let change = job.apply(JobEvent::Fail).expect("fail running job");

        assert_eq!(change.from, JobState::Running);
        assert_eq!(change.to, JobState::Failed);
        assert!(job.state().is_terminal());
        assert!(job.apply(JobEvent::Complete).is_err());
    }

    #[test]
    fn admission_or_deadline_failure_can_terminate_a_queued_job() {
        let mut job = Job::new(JobId::new(5));
        job.apply(JobEvent::Queue).expect("queue");

        let change = job.apply(JobEvent::Fail).expect("fail queued job");

        assert_eq!(change.from, JobState::Queued);
        assert_eq!(change.to, JobState::Failed);
        assert!(job.state().is_terminal());
    }
}
