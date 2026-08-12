//! Manifest-backed model, adapter, and capability resolution.
//!
//! Client intent is untrusted. This module turns it into one exact
//! [`ExecutionSelection`] only after checking workflow support, adapter/base
//! compatibility, and the scoped capability allow-list.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use lawos_protocol::{
    AdapterHandle, AdapterRequest, AuthorizationSnapshot, CapabilityHandle, ExecutionIntent,
    ExecutionSelection, ModelHandle, SelectedAdapter, SelectedModel, WorkerCapabilities, Workflow,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// One mounted model revision visible to routing policy.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelManifest {
    /// Opaque handle accepted on the local protocol.
    pub handle: ModelHandle,
    /// Stable package identifier.
    pub model_id: String,
    /// Immutable package revision.
    pub revision: String,
    /// Higher values win automatic selection; handles break ties.
    #[serde(default)]
    pub priority: i32,
    /// Workflows this revision has been validated to execute.
    pub workflows: BTreeSet<Workflow>,
    /// Required minimum context capacity, when pinned by the package manifest.
    #[serde(default)]
    pub context_capacity: Option<u64>,
    /// Required semantic tokenizer ABI, when pinned by the package manifest.
    #[serde(default)]
    pub tokenizer_abi: Option<String>,
}

/// One mounted runtime `LoRA` revision visible to routing policy.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AdapterManifest {
    /// Opaque handle accepted on the local protocol.
    pub handle: AdapterHandle,
    /// Stable package identifier.
    pub adapter_id: String,
    /// Immutable package revision.
    pub revision: String,
    /// Exact model revision against which this adapter was built.
    pub base_model: ModelHandle,
    /// Higher values win automatic selection; handles break ties.
    #[serde(default)]
    pub priority: i32,
    /// Workflows this adapter has been validated to execute.
    pub workflows: BTreeSet<Workflow>,
}

/// Scoped access granted to one local client or security domain.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CapabilityManifest {
    /// Opaque capability presented with a submission.
    pub handle: CapabilityHandle,
    /// Model revisions this capability may execute.
    pub allowed_models: BTreeSet<ModelHandle>,
    /// Adapter revisions this capability may execute.
    #[serde(default)]
    pub allowed_adapters: BTreeSet<AdapterHandle>,
    /// Absolute Unix-millisecond expiration for this grant.
    #[serde(default)]
    pub expires_unix_ms: Option<u64>,
}

/// Versioned daemon registry persisted as JSON.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RegistryManifest {
    /// Registry schema version. The current implementation accepts only `1`.
    pub schema_version: u16,
    /// Mounted immutable model revisions.
    pub models: Vec<ModelManifest>,
    /// Mounted immutable adapter revisions.
    #[serde(default)]
    pub adapters: Vec<AdapterManifest>,
    /// Scoped client capabilities.
    pub capabilities: Vec<CapabilityManifest>,
}

/// Registry loading, validation, authorization, or compatibility failure.
#[derive(Debug, Error)]
pub enum RegistryError {
    /// The manifest could not be read.
    #[error("reading runtime registry: {0}")]
    Read(#[source] std::io::Error),
    /// The manifest is not valid JSON for the current schema.
    #[error("parsing runtime registry: {0}")]
    Parse(#[source] serde_json::Error),
    /// Only an explicitly supported schema is accepted.
    #[error("unsupported runtime registry schema {0}; expected 1")]
    UnsupportedSchema(u16),
    /// A supposedly opaque handle occurred more than once.
    #[error("duplicate {kind} handle {handle}")]
    DuplicateHandle {
        /// Manifest namespace containing the duplicate.
        kind: &'static str,
        /// Repeated opaque handle.
        handle: String,
    },
    /// A manifest points at an artifact that is not mounted.
    #[error("{owner} references unknown {kind} handle {handle}")]
    DanglingHandle {
        /// Manifest entry containing the invalid reference.
        owner: String,
        /// Referenced manifest namespace.
        kind: &'static str,
        /// Unknown opaque handle.
        handle: String,
    },
    /// The submitted capability is unknown.
    #[error("unknown capability handle {0}")]
    UnknownCapability(String),
    /// An exact model handle is unknown.
    #[error("unknown model handle {0}")]
    UnknownModel(String),
    /// An exact adapter handle is unknown.
    #[error("unknown adapter handle {0}")]
    UnknownAdapter(String),
    /// The capability does not authorize an artifact.
    #[error("capability {capability} does not authorize {kind} {handle}")]
    Unauthorized {
        /// Capability that rejected access.
        capability: String,
        /// Rejected artifact namespace.
        kind: &'static str,
        /// Rejected artifact handle.
        handle: String,
    },
    /// No authorized model can execute the workflow.
    #[error("no authorized model supports workflow {0:?}")]
    NoCompatibleModel(Workflow),
    /// An exact artifact was not validated for the workflow.
    #[error("{kind} {handle} does not support workflow {workflow:?}")]
    UnsupportedWorkflow {
        /// Rejected artifact namespace.
        kind: &'static str,
        /// Rejected artifact handle.
        handle: String,
        /// Requested workflow.
        workflow: Workflow,
    },
    /// A requested adapter was built for a different exact base revision.
    #[error("adapter {adapter} requires model {expected}, but request resolved to {actual}")]
    IncompatibleAdapter {
        /// Rejected adapter handle.
        adapter: String,
        /// Model handle encoded in the adapter manifest.
        expected: String,
        /// Model selected for this request.
        actual: String,
    },
    /// The capability grant has expired.
    #[error("capability {capability} expired at Unix millisecond {expires_unix_ms}")]
    ExpiredCapability {
        /// Expired capability handle.
        capability: String,
        /// Registry-pinned expiration instant.
        expires_unix_ms: u64,
    },
    /// The worker's startup handshake does not match the selected package.
    #[error("worker capability negotiation failed: {0}")]
    WorkerCapability(String),
}

/// Validated, deterministic in-memory registry.
#[derive(Clone, Debug)]
pub struct ExecutionRegistry {
    models: BTreeMap<ModelHandle, ModelManifest>,
    adapters: BTreeMap<AdapterHandle, AdapterManifest>,
    capabilities: BTreeMap<CapabilityHandle, CapabilityManifest>,
    revision: String,
}

impl ExecutionRegistry {
    /// Returns the public identity for one registered model handle.
    #[must_use]
    pub fn model_identity(&self, handle: &ModelHandle) -> Option<SelectedModel> {
        self.models.get(handle).map(|model| SelectedModel {
            handle: model.handle.clone(),
            model_id: model.model_id.clone(),
            revision: model.revision.clone(),
        })
    }

    /// Loads and validates a JSON registry manifest.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] for I/O, JSON, schema, or reference failures.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, RegistryError> {
        let bytes = fs::read(path).map_err(RegistryError::Read)?;
        let manifest = serde_json::from_slice(&bytes).map_err(RegistryError::Parse)?;
        Self::from_manifest(manifest)
    }

    /// Validates a registry manifest and indexes its handles.
    ///
    /// # Errors
    ///
    /// Rejects unsupported schemas, duplicate handles, and dangling references.
    pub fn from_manifest(manifest: RegistryManifest) -> Result<Self, RegistryError> {
        if manifest.schema_version != 1 {
            return Err(RegistryError::UnsupportedSchema(manifest.schema_version));
        }

        let revision = registry_revision(&manifest);
        let mut models = BTreeMap::new();
        for model in manifest.models {
            let handle = model.handle.clone();
            if models.insert(handle.clone(), model).is_some() {
                return Err(RegistryError::DuplicateHandle {
                    kind: "model",
                    handle: handle.0,
                });
            }
        }

        let mut adapters = BTreeMap::new();
        for adapter in manifest.adapters {
            if !models.contains_key(&adapter.base_model) {
                return Err(RegistryError::DanglingHandle {
                    owner: adapter.handle.0.clone(),
                    kind: "model",
                    handle: adapter.base_model.0.clone(),
                });
            }
            let handle = adapter.handle.clone();
            if adapters.insert(handle.clone(), adapter).is_some() {
                return Err(RegistryError::DuplicateHandle {
                    kind: "adapter",
                    handle: handle.0,
                });
            }
        }

        let mut capabilities = BTreeMap::new();
        for capability in manifest.capabilities {
            for model in &capability.allowed_models {
                if !models.contains_key(model) {
                    return Err(RegistryError::DanglingHandle {
                        owner: capability.handle.0.clone(),
                        kind: "model",
                        handle: model.0.clone(),
                    });
                }
            }
            for adapter in &capability.allowed_adapters {
                if !adapters.contains_key(adapter) {
                    return Err(RegistryError::DanglingHandle {
                        owner: capability.handle.0.clone(),
                        kind: "adapter",
                        handle: adapter.0.clone(),
                    });
                }
            }
            let handle = capability.handle.clone();
            if capabilities.insert(handle.clone(), capability).is_some() {
                return Err(RegistryError::DuplicateHandle {
                    kind: "capability",
                    handle: handle.0,
                });
            }
        }

        Ok(Self {
            models,
            adapters,
            capabilities,
            revision,
        })
    }

    /// Minimal honest registry for the mock worker.
    ///
    /// It intentionally contains no `LoRA`: automatic routing returns `None`
    /// until a real adapter revision is installed in a supplied manifest.
    ///
    /// # Panics
    ///
    /// Panics only if this compile-time built-in manifest is changed into an
    /// invalid registry. External manifests always return a typed error.
    #[must_use]
    pub fn mock_default() -> Self {
        let model_handle = ModelHandle::new("model/mock-contract-base@1");
        Self::from_manifest(RegistryManifest {
            schema_version: 1,
            models: vec![ModelManifest {
                handle: model_handle.clone(),
                model_id: "mock-contract-base".to_owned(),
                revision: "1".to_owned(),
                priority: 0,
                workflows: [Workflow::ContractQa].into_iter().collect(),
                context_capacity: Some(8_192),
                tokenizer_abi: Some("mock-tokenizer-v1".to_owned()),
            }],
            adapters: Vec::new(),
            capabilities: vec![CapabilityManifest {
                handle: CapabilityHandle::new("local-contract-reader"),
                allowed_models: [model_handle].into_iter().collect(),
                allowed_adapters: BTreeSet::new(),
                expires_unix_ms: None,
            }],
        })
        .expect("built-in registry must be valid")
    }

    /// Resolves and authorizes one untrusted client intent.
    ///
    /// Automatic choices are deterministic: descending manifest priority,
    /// then ascending opaque handle. Automatic adapter routing is optional and
    /// returns no adapter when no authorized compatible candidate exists.
    ///
    /// # Errors
    ///
    /// Rejects unknown handles, unauthorized artifacts, workflow mismatches,
    /// and adapters built for a different exact model revision.
    pub fn resolve(&self, intent: &ExecutionIntent) -> Result<ExecutionSelection, RegistryError> {
        self.authorize(intent, now_unix_ms())
            .map(|(selection, _)| selection)
    }

    /// Resolves a request and freezes the capability grant used for dispatch.
    ///
    /// # Errors
    ///
    /// Returns a routing error or rejects an already-expired capability.
    pub fn authorize(
        &self,
        intent: &ExecutionIntent,
        authorized_unix_ms: u64,
    ) -> Result<(ExecutionSelection, AuthorizationSnapshot), RegistryError> {
        let capability = self
            .capabilities
            .get(&intent.capability)
            .ok_or_else(|| RegistryError::UnknownCapability(intent.capability.0.clone()))?;
        if capability
            .expires_unix_ms
            .is_some_and(|expires| expires <= authorized_unix_ms)
        {
            return Err(RegistryError::ExpiredCapability {
                capability: capability.handle.0.clone(),
                expires_unix_ms: capability.expires_unix_ms.unwrap_or_default(),
            });
        }
        let model = self.resolve_model(intent, capability)?;
        let adapter = self.resolve_adapter(intent, capability, model)?;

        let selection = ExecutionSelection {
            capability: intent.capability.clone(),
            workflow: intent.workflow,
            model: SelectedModel {
                handle: model.handle.clone(),
                model_id: model.model_id.clone(),
                revision: model.revision.clone(),
            },
            adapter: adapter.map(|adapter| SelectedAdapter {
                handle: adapter.handle.clone(),
                adapter_id: adapter.adapter_id.clone(),
                revision: adapter.revision.clone(),
            }),
        };
        let snapshot = AuthorizationSnapshot {
            capability: capability.handle.clone(),
            registry_revision: self.revision.clone(),
            authorized_unix_ms,
            expires_unix_ms: capability.expires_unix_ms,
        };
        Ok((selection, snapshot))
    }

    /// Checks the worker handshake against the exact selected model package.
    ///
    /// # Errors
    ///
    /// Rejects model, context, tokenizer, adapter, cancellation, or load mismatches.
    pub fn negotiate(
        &self,
        selection: &ExecutionSelection,
        worker: &WorkerCapabilities,
    ) -> Result<(), RegistryError> {
        if let Some(failure) = &worker.load_failure {
            return Err(RegistryError::WorkerCapability(failure.clone()));
        }
        if worker.model != selection.model {
            return Err(RegistryError::WorkerCapability(format!(
                "worker serves {}, request selected {}",
                worker.model.handle.0, selection.model.handle.0
            )));
        }
        let model = self
            .models
            .get(&selection.model.handle)
            .ok_or_else(|| RegistryError::UnknownModel(selection.model.handle.0.clone()))?;
        if model
            .context_capacity
            .is_some_and(|required| worker.context_capacity < required)
        {
            return Err(RegistryError::WorkerCapability(format!(
                "context capacity {} is below required {}",
                worker.context_capacity,
                model.context_capacity.unwrap_or_default()
            )));
        }
        if model
            .tokenizer_abi
            .as_ref()
            .is_some_and(|expected| expected != &worker.tokenizer_abi)
        {
            return Err(RegistryError::WorkerCapability(
                "tokenizer ABI does not match the model package".to_owned(),
            ));
        }
        if selection.adapter.is_some() && !worker.adapters {
            return Err(RegistryError::WorkerCapability(
                "selected adapter is unsupported by the worker".to_owned(),
            ));
        }
        if !worker.cancellation {
            return Err(RegistryError::WorkerCapability(
                "worker does not implement cancellation".to_owned(),
            ));
        }
        Ok(())
    }

    fn resolve_model(
        &self,
        intent: &ExecutionIntent,
        capability: &CapabilityManifest,
    ) -> Result<&ModelManifest, RegistryError> {
        let adapter_base = match &intent.adapter {
            AdapterRequest::Exact { adapter } => {
                self.adapters.get(adapter).map(|entry| &entry.base_model)
            }
            AdapterRequest::Auto | AdapterRequest::Disabled => None,
        };
        if let Some(handle) = intent.model.as_ref().or(adapter_base) {
            let model = self
                .models
                .get(handle)
                .ok_or_else(|| RegistryError::UnknownModel(handle.0.clone()))?;
            if !capability.allowed_models.contains(handle) {
                return Err(RegistryError::Unauthorized {
                    capability: capability.handle.0.clone(),
                    kind: "model",
                    handle: handle.0.clone(),
                });
            }
            if !model.workflows.contains(&intent.workflow) {
                return Err(RegistryError::UnsupportedWorkflow {
                    kind: "model",
                    handle: handle.0.clone(),
                    workflow: intent.workflow,
                });
            }
            return Ok(model);
        }

        self.models
            .values()
            .filter(|model| {
                capability.allowed_models.contains(&model.handle)
                    && model.workflows.contains(&intent.workflow)
            })
            .max_by(|left, right| {
                left.priority
                    .cmp(&right.priority)
                    .then_with(|| right.handle.cmp(&left.handle))
            })
            .ok_or(RegistryError::NoCompatibleModel(intent.workflow))
    }

    fn resolve_adapter<'a>(
        &'a self,
        intent: &ExecutionIntent,
        capability: &CapabilityManifest,
        model: &ModelManifest,
    ) -> Result<Option<&'a AdapterManifest>, RegistryError> {
        match &intent.adapter {
            AdapterRequest::Disabled => Ok(None),
            AdapterRequest::Auto => Ok(self
                .adapters
                .values()
                .filter(|adapter| {
                    capability.allowed_adapters.contains(&adapter.handle)
                        && adapter.base_model == model.handle
                        && adapter.workflows.contains(&intent.workflow)
                })
                .max_by(|left, right| {
                    left.priority
                        .cmp(&right.priority)
                        .then_with(|| right.handle.cmp(&left.handle))
                })),
            AdapterRequest::Exact { adapter: handle } => {
                let adapter = self
                    .adapters
                    .get(handle)
                    .ok_or_else(|| RegistryError::UnknownAdapter(handle.0.clone()))?;
                if !capability.allowed_adapters.contains(handle) {
                    return Err(RegistryError::Unauthorized {
                        capability: capability.handle.0.clone(),
                        kind: "adapter",
                        handle: handle.0.clone(),
                    });
                }
                if adapter.base_model != model.handle {
                    return Err(RegistryError::IncompatibleAdapter {
                        adapter: handle.0.clone(),
                        expected: adapter.base_model.0.clone(),
                        actual: model.handle.0.clone(),
                    });
                }
                if !adapter.workflows.contains(&intent.workflow) {
                    return Err(RegistryError::UnsupportedWorkflow {
                        kind: "adapter",
                        handle: handle.0.clone(),
                        workflow: intent.workflow,
                    });
                }
                Ok(Some(adapter))
            }
        }
    }
}

fn registry_revision(manifest: &RegistryManifest) -> String {
    let bytes = serde_json::to_vec(manifest).unwrap_or_default();
    let digest = Sha256::digest(bytes);
    format!("sha256:{digest:x}")
}

fn now_unix_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use lawos_protocol::{
        AdapterHandle, AdapterRequest, CapabilityHandle, ExecutionIntent, ModelHandle, Workflow,
    };

    use super::{
        AdapterManifest, CapabilityManifest, ExecutionRegistry, ModelManifest, RegistryError,
        RegistryManifest,
    };

    fn set<T: Ord>(values: impl IntoIterator<Item = T>) -> BTreeSet<T> {
        values.into_iter().collect()
    }

    fn registry() -> ExecutionRegistry {
        let base = ModelHandle::new("model/base@abc");
        let other = ModelHandle::new("model/other@def");
        let qa = AdapterHandle::new("adapter/qa@123");
        let qa_lower = AdapterHandle::new("adapter/qa-lower@456");
        ExecutionRegistry::from_manifest(RegistryManifest {
            schema_version: 1,
            models: vec![
                ModelManifest {
                    handle: base.clone(),
                    model_id: "base".to_owned(),
                    revision: "abc".to_owned(),
                    priority: 10,
                    workflows: set([Workflow::ContractQa, Workflow::ClauseExtraction]),
                    context_capacity: None,
                    tokenizer_abi: None,
                },
                ModelManifest {
                    handle: other,
                    model_id: "other".to_owned(),
                    revision: "def".to_owned(),
                    priority: 0,
                    workflows: set([Workflow::ContractQa]),
                    context_capacity: None,
                    tokenizer_abi: None,
                },
            ],
            adapters: vec![
                AdapterManifest {
                    handle: qa.clone(),
                    adapter_id: "qa".to_owned(),
                    revision: "123".to_owned(),
                    base_model: base.clone(),
                    priority: 20,
                    workflows: set([Workflow::ContractQa]),
                },
                AdapterManifest {
                    handle: qa_lower.clone(),
                    adapter_id: "qa-lower".to_owned(),
                    revision: "456".to_owned(),
                    base_model: base.clone(),
                    priority: 5,
                    workflows: set([Workflow::ContractQa]),
                },
            ],
            capabilities: vec![CapabilityManifest {
                handle: CapabilityHandle::new("cap/read"),
                allowed_models: set([base, ModelHandle::new("model/other@def")]),
                allowed_adapters: set([qa, qa_lower]),
                expires_unix_ms: None,
            }],
        })
        .expect("valid registry")
    }

    fn intent(adapter: AdapterRequest) -> ExecutionIntent {
        ExecutionIntent {
            capability: CapabilityHandle::new("cap/read"),
            workflow: Workflow::ContractQa,
            model: None,
            adapter,
        }
    }

    #[test]
    fn auto_selects_highest_priority_compatible_authorized_adapter() {
        let selection = registry()
            .resolve(&intent(AdapterRequest::Auto))
            .expect("resolve");

        assert_eq!(selection.model.model_id, "base");
        assert_eq!(
            selection.adapter.expect("adapter").handle,
            AdapterHandle::new("adapter/qa@123")
        );
    }

    #[test]
    fn disabled_adapter_runs_authorized_base_only() {
        let selection = registry()
            .resolve(&intent(AdapterRequest::Disabled))
            .expect("resolve");
        assert!(selection.adapter.is_none());
    }

    #[test]
    fn exact_adapter_requires_capability_authorization() {
        let mut request = intent(AdapterRequest::Exact {
            adapter: AdapterHandle::new("adapter/qa@123"),
        });
        request.capability = CapabilityHandle::new("unknown");

        assert!(matches!(
            registry().resolve(&request),
            Err(RegistryError::UnknownCapability(_))
        ));
    }

    #[test]
    fn expired_capability_is_rejected_before_selection() {
        let model = ModelHandle::new("model/expiring@1");
        let registry = ExecutionRegistry::from_manifest(RegistryManifest {
            schema_version: 1,
            models: vec![ModelManifest {
                handle: model.clone(),
                model_id: "expiring".to_owned(),
                revision: "1".to_owned(),
                priority: 0,
                workflows: set([Workflow::ContractQa]),
                context_capacity: None,
                tokenizer_abi: None,
            }],
            adapters: Vec::new(),
            capabilities: vec![CapabilityManifest {
                handle: CapabilityHandle::new("cap/expired"),
                allowed_models: set([model]),
                allowed_adapters: BTreeSet::new(),
                expires_unix_ms: Some(100),
            }],
        })
        .expect("registry");
        let intent = ExecutionIntent {
            capability: CapabilityHandle::new("cap/expired"),
            workflow: Workflow::ContractQa,
            model: None,
            adapter: AdapterRequest::Disabled,
        };
        assert!(matches!(
            registry.authorize(&intent, 100),
            Err(RegistryError::ExpiredCapability { .. })
        ));
    }

    #[test]
    fn adapter_must_match_exact_base_revision() {
        let mut request = intent(AdapterRequest::Exact {
            adapter: AdapterHandle::new("adapter/qa@123"),
        });
        request.model = Some(ModelHandle::new("model/other@def"));

        assert!(matches!(
            registry().resolve(&request),
            Err(RegistryError::IncompatibleAdapter { .. })
        ));
    }

    #[test]
    fn exact_adapter_must_be_in_the_capability_allow_list() {
        let mut registry = registry();
        registry
            .capabilities
            .get_mut(&CapabilityHandle::new("cap/read"))
            .expect("capability")
            .allowed_adapters
            .clear();

        assert!(matches!(
            registry.resolve(&intent(AdapterRequest::Exact {
                adapter: AdapterHandle::new("adapter/qa@123"),
            })),
            Err(RegistryError::Unauthorized {
                kind: "adapter",
                ..
            })
        ));
    }

    #[test]
    fn exact_adapter_infers_its_base_when_model_is_automatic() {
        let mut registry = registry();
        registry
            .models
            .get_mut(&ModelHandle::new("model/other@def"))
            .expect("other model")
            .priority = 100;

        let selection = registry
            .resolve(&intent(AdapterRequest::Exact {
                adapter: AdapterHandle::new("adapter/qa@123"),
            }))
            .expect("resolve exact adapter");

        assert_eq!(selection.model.handle, ModelHandle::new("model/base@abc"));
        assert_eq!(
            selection.adapter.expect("adapter").handle,
            AdapterHandle::new("adapter/qa@123")
        );
    }

    #[test]
    fn mock_registry_does_not_claim_a_nonexistent_lora() {
        let selection = ExecutionRegistry::mock_default()
            .resolve(&ExecutionIntent::local_contract_qa())
            .expect("resolve");
        assert!(selection.adapter.is_none());
    }
}
