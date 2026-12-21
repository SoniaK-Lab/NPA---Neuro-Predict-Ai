# NeuroPredict-AI Full Implementation Roadmap

**Baseline:** `main` at the start of this work (December 2026)  
**Delivery approach:** Incremental, full-scope, preserve existing functionality  
**Status:** Proposed implementation plan; not a claim that the listed work is complete

## 1. Objectives and guardrails

Deliver a reliable, secure, maintainable clinical decision-support platform covering the existing FastAPI backend, React applications, PostgreSQL/SQLAlchemy data layer, imaging pipeline, AI/ML lifecycle, integrations, observability and deployment.

The implementation must:

1. Preserve working routes, request/response contracts, database records and user workflows unless a versioned migration is approved.
2. Prefer small, reviewable changes behind tests and feature flags over a rewrite.
3. Treat the current code and executable tests as evidence; historical status documents and feature matrices are hypotheses until verified.
4. Never silently substitute random weights, fabricated scores or development mocks for real inference.
5. Keep training, validation and inference data lineage reproducible.
6. Treat all model outputs as investigational decision support until clinical evidence, intended-use definition and applicable regulatory review support a stronger claim.
7. Keep protected health information out of logs, telemetry, fixtures, public artifacts and unapproved external services.

## 2. Current baseline and implications

The repository includes a FastAPI/Python backend, React/TypeScript/Vite clinician and admin frontends, PostgreSQL/SQLAlchemy, Redis, PyTorch, DICOM/MRI processing, Docker and Kubernetes-related assets, plus integration modules.

Recent commits on `main` include OASIS-2 dataset matching and validation work, visit-level CDR target derivation, and a gated MRI-only 3D CNN training/evaluation path with participant-disjoint splitting. This work is the immediate AI baseline and must be inspected and tested before redesign.

Earlier inspection also identified a 50-feature MLP prediction service with Alzheimer’s and Parkinson’s heads, placeholder attention/feature-importance behavior and a confidence calculation that should not be interpreted as calibrated uncertainty. Re-check the current implementation because recent commits may have changed it.

Key baseline questions to resolve in Phase 0:

- Does the OASIS-2 pipeline run end-to-end from documented inputs to a reproducible evaluation artifact?
- Are participant IDs disjoint across train/validation/test, including repeat visits and derived files?
- Are label derivation, missingness, class balance, preprocessing and exclusion rules documented and tested?
- Does the MRI model serve inference through the production API, or is it currently an offline research pipeline?
- Are multimodal inference claims backed by actual MRI, biomarker and cognitive branches with a defined missing-modality policy?
- Which frontend, backend and admin routes are actively used, and what compatibility constraints do they impose?
- Which existing security, backup, monitoring and integration capabilities are actually configured and tested?
- Reconcile `STATUS.md`, model-readiness documentation, SRS and implementation checklists into one evidence-based status register.

## 3. Workstreams and deliverables

### A. Baseline, contracts and quality engineering

**Deliverables**
- Architecture and dependency map, route inventory, database schema/migration inventory and frontend route/API map.
- Current-state test report, known regressions list and reproducible local development instructions.
- Versioned API contract snapshots for critical workflows.
- Single authoritative feature register with statuses: implemented-and-tested, implemented-unverified, partial, planned, blocked.
- CI pipeline for lint, type checks, unit tests, integration tests, migration checks and dependency/security scans.

**Acceptance**
- Existing critical workflows have automated regression coverage.
- A clean environment can install, migrate, start and run smoke tests using documented commands.
- No undocumented breaking API or schema change is introduced.

### B. AI/ML and imaging

**B1. Research pipeline hardening**
- Audit OASIS-2 ingestion, participant matching, visit alignment, CDR target derivation, label quality and dataset versioning.
- Enforce participant-level split isolation; add tests that fail on leakage.
- Record preprocessing configuration, code revision, dataset manifest/hash, random seeds, environment, model configuration and metrics with every run.
- Add class balance, missingness, subgroup and data-quality reports.
- Define a locked evaluation protocol before tuning against the held-out test set.

**B2. MRI-only model**
- Validate the 3D CNN data loader, image orientation/spacing, resampling, intensity normalisation, crop/pad rules and handling of corrupt or incomplete volumes.
- Compare against simple clinical and image baselines; report AUROC, AUPRC, sensitivity, specificity, calibration and confidence intervals where appropriate.
- Evaluate at participant level and report cohort characteristics and limitations.
- Save versioned checkpoints with architecture/preprocessing metadata and integrity hashes.
- Add inference parity tests to prove training-time and serving-time preprocessing are equivalent.

**B3. Multimodal model (only after modality data and labels are evidenced)**
- Define a typed modality contract for MRI, biomarkers and cognitive/clinical inputs.
- Implement separate modality encoders, explicit missing-modality masks and a fusion layer only where supported by sufficient aligned data.
- Compare late fusion and attention fusion against unimodal baselines. Attention weights are not, by themselves, clinical explanations.
- Keep disease-specific heads and output schemas stable; do not expose an unavailable modality as if it were used.
- If multimodal evidence is not yet available, ship MRI-only research/inference separately and mark other modalities as unavailable.

**B4. Calibration, explainability and clinical safety**
- Replace heuristic “confidence” with validated calibration/uncertainty methods and clear terminology.
- Add model cards, intended-use boundaries, known failure modes, subgroup performance and data provenance.
- Use appropriate explanation methods with fidelity checks; distinguish model explanations from causal or clinical explanations.
- Define out-of-distribution, low-quality image, missing-data and abstention behavior.
- No automated diagnosis or treatment recommendation without a separately approved clinical evidence and governance process.

**Acceptance**
- Reproducible runs and participant-disjoint evaluation.
- No production prediction from an unverified/random checkpoint.
- API exposes model version, input completeness, quality/abstention status and calibrated outputs only when supported.
- Independent review of the evaluation protocol and results before clinical pilot use.

### C. Backend and data platform

- Preserve FastAPI routers and existing contracts while consolidating duplicate logic behind service interfaces.
- Add schema validation, consistent error envelopes, pagination limits and request correlation IDs.
- Review async database session lifecycle, transaction boundaries, indexes, N+1 queries and Redis cache invalidation.
- Use Alembic for all schema changes; test upgrade and rollback paths against representative data.
- Define patient, visit, study, imaging asset, prediction, model version and audit relationships with explicit retention/deletion rules.
- Add idempotency and retry handling for imports and external integrations.
- Separate research/training data access from clinical application data access.
- Ensure logs redact identifiers and clinical payloads.

### D. Frontend and user experience

- Inventory clinician and admin apps and identify the canonical supported workflows before changing navigation.
- Preserve authentication, patient management, prediction history and dashboard flows.
- Add typed API clients and consistent loading, empty, error, permission and stale-data states.
- Improve patient timeline and visit comparison, imaging study status/quality display, prediction provenance and model-version visibility.
- Build reporting and export workflows with audit trail, access control and explicit “decision support / not diagnosis” language.
- Admin capabilities: user/role management, model registry, deployment status, audit search and system health.
- Add accessibility checks, responsive layouts and frontend unit/component/E2E tests.

### E. Security, privacy and governance

- Rotate any credentials or keys found in repository history/configuration; use environment-specific secret management.
- Ensure development credentials cannot be used in staging or production. Do not commit real secrets.
- Enforce TLS at deployment boundaries, secure cookies/token lifecycle, MFA where appropriate, RBAC and least privilege.
- Validate upload size, file type, DICOM metadata, decompression limits and malware scanning; quarantine untrusted files.
- Encrypt storage and backups, test key rotation and document access boundaries.
- Add immutable/security-relevant audit events for access, exports, prediction generation and model promotion.
- Perform threat modelling, dependency/container scans, SAST, DAST and independent penetration testing.
- Complete DPIA and data-processing/retention assessments for the actual deployment context.
- For UK deployment, assess UK GDPR, Data Protection Act 2018, NHS DSPT/DTAC expectations where applicable, MHRA software-as-a-medical-device classification and clinical safety standards with qualified specialists. Do not claim compliance based solely on implementation.

### F. Integrations, operations and reliability

- Verify FHIR R4, HL7 v2, PACS and EHR adapters against sandbox systems and documented profiles.
- Add authentication, message validation, idempotency, dead-letter handling and reconciliation for integration traffic.
- Establish health/readiness/liveness checks and service-level indicators.
- Configure Prometheus/Grafana dashboards and actionable alerts; avoid PHI in metrics labels.
- Validate backup restore, point-in-time recovery, retention and disaster-recovery runbooks.
- Load-test critical patient search, imaging upload and prediction paths with synthetic/non-PHI test data.
- Establish staged deployments, rollback procedure, migration safety and release notes.

## 4. Delivery sequence

Estimates are planning ranges, not commitments. Clinical data access, approvals and independent validation can extend the schedule.

| Stage | Indicative duration | Primary outcome | Exit gate |
|---|---:|---|---|
| 0. Baseline verification | 1–2 weeks | Inventory, test baseline, data/model audit, risk register | Reproducible build and agreed contracts |
| 1. Reliability foundation | 2–4 weeks | CI, regression tests, migration safety, security fixes, API consistency | Critical workflows pass automated checks |
| 2. MRI research pipeline | 3–6 weeks | Reproducible OASIS-2 pipeline, leakage-safe evaluation, model artifacts | Independent review of protocol/results |
| 3. Serving and clinical workflow | 3–5 weeks | Versioned inference contract, quality/abstention handling, clinician UI integration | End-to-end test with non-clinical test data |
| 4. Multimodal and explainability | 4–10+ weeks | Evidence-backed modality encoders/fusion, calibration, explanation validation | Data sufficiency and validation gate |
| 5. Product completeness | 4–8 weeks | Reporting, longitudinal views, admin/model governance, integrations | Role-based E2E acceptance |
| 6. Production readiness | 3–6 weeks | Security assessment, performance, backup/DR, operational runbooks | Security, reliability and governance sign-off |
| 7. Clinical evaluation | Separately governed | Prospective/retrospective clinical evidence and regulatory pathway | Approval by clinical and regulatory owners |

Workstreams can overlap after Stage 0, but later stages must not bypass their exit gates.

## 5. First implementation backlog

### Sprint 0 — repository truth and safety
- [ ] Run backend, frontend and admin test suites; record failures without masking them.
- [ ] Inspect latest OASIS-2 scripts, configs, tests, generated artifacts and documentation.
- [ ] Verify participant-level split isolation and target derivation with adversarial tests.
- [ ] Confirm no PHI or dataset files are committed unintentionally.
- [ ] Inventory all prediction endpoints and checkpoint loading/fallback behavior.
- [ ] Snapshot OpenAPI contracts and frontend API usage.
- [ ] Inspect Docker Compose, Kubernetes manifests, CI workflows and environment configuration for unsafe defaults.
- [ ] Create a baseline issue register with severity, owner, dependencies and evidence.

### Sprint 1 — quality and safe inference
- [ ] Add CI for Python tests/lint/type checks and frontend lint/type/build/tests.
- [ ] Add regression tests for auth, patient CRUD, prediction request validation and 503 behavior when no valid model is available.
- [ ] Add model artifact metadata/schema validation and checksum verification.
- [ ] Make model availability and readiness visible via health/readiness endpoints without exposing sensitive paths.
- [ ] Add API contract tests for existing frontend-critical endpoints.
- [ ] Document development-only mock behavior and prove it cannot activate in production settings.

### Sprint 2 — data/model reproducibility
- [ ] Formalise dataset manifest and preprocessing config.
- [ ] Add split leakage, duplicate participant, label consistency and missing-data tests.
- [ ] Add run metadata and structured evaluation report output.
- [ ] Add inference preprocessing parity tests.
- [ ] Establish baseline metrics and confidence intervals; keep held-out test set locked.

### Sprint 3 — product integration
- [ ] Wire model version, data quality, missingness and abstention state into prediction API/UI.
- [ ] Add clinician-facing prediction provenance and limitations.
- [ ] Add role and audit tests for viewing/exporting clinical records and reports.
- [ ] Add a minimal end-to-end test: login → patient → visit/study → valid prediction or explicit unavailable response → audit event.

## 6. Proposed code-level changes (gated by baseline findings)

Do not apply these as blind refactors. First map the existing equivalent modules and reuse them where possible.

| Area | Change | Why |
|---|---|---|
| ML training | Add typed experiment config, dataset manifest and run metadata | Reproducibility |
| ML evaluation | Add participant split and leakage assertions | Prevent inflated metrics |
| Model registry | Validate artifact schema, hash, preprocessing and model version at load | Safe model lifecycle |
| Inference service | Return explicit unavailable/abstain states for invalid artifact, poor input or unsupported modality | Prevent misleading predictions |
| API schemas | Add backward-compatible optional provenance/quality fields; version breaking changes | Preserve clients |
| Backend tests | Contract, migration, auth and failure-path tests | Regression control |
| Frontend | Render model/data provenance and unavailable states | Clinical transparency |
| CI | Add build, test, security and artifact checks | Repeatable delivery |

Example inference response direction (adapt to the current schema rather than replacing it):

```json
{
  "status": "available",
  "model": {
    "name": "neuro-mri-cdr",
    "version": "0.1.0",
    "artifact_sha256": "<verified-artifact-hash>"
  },
  "input_quality": {
    "status": "accepted",
    "missing_modalities": ["biomarkers", "cognitive"]
  },
  "outputs": {
    "cdr_prediction": {
      "value": null,
      "calibration_status": "not_established"
    }
  },
  "limitations": [
    "Research model; not validated for clinical diagnosis."
  ]
}
```

The example is a contract-design illustration, not a proposed clinical output or a claim that the current API supports it.

## 7. Definition of done

A feature is complete only when:
- Acceptance criteria and intended user role are documented.
- Automated unit/integration/contract tests cover success, validation, permission and failure paths.
- Database changes have tested Alembic migrations and safe rollback/forward recovery.
- Logs and metrics contain no unnecessary PHI.
- API and user documentation are updated.
- Accessibility and security implications are reviewed.
- Feature is observable, reversible and deployable behind a flag where risk warrants.
- Clinical/AI claims are supported by the correct evidence and approval.

## 8. Risks and decisions requiring owners

| Risk / decision | Required action |
|---|---|
| Dataset access, consent and permitted use | Confirm provenance, licence, consent and governance before training or distribution |
| OASIS-2 target validity | Have a clinical/data-science reviewer approve target definition and intended prediction task |
| MRI-only vs multimodal scope | Keep separate model tracks until aligned multimodal cohort is demonstrated |
| Conflicting project documentation | Replace status assertions with evidence-linked register |
| Fork/upstream relationship | Confirm source-of-truth and contribution policy before syncing upstream |
| Regulatory intended purpose | Define target users, population, workflow, claims and jurisdiction with clinical/regulatory leads |
| Security and PHI | Complete threat model, DPIA and independent security review before real patient deployment |
| Timeline | Re-estimate after Stage 0 based on test debt, data access and integration partners |

## 9. Immediate next action

Start with Stage 0 on a dedicated branch. Do not change the production model architecture until the latest OASIS-2 pipeline, data contract, test coverage and API integration have been verified. Deliver a baseline report and prioritised issues first, then implement the smallest safety-critical changes with regression tests.
