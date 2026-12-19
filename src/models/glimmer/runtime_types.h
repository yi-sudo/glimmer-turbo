#pragma once

#include "models/common/qwen/frontend/frontend.h"
#include "models/glimmer/program/program.h"
#include "models/glimmer/session/session.h"
#include "models/glimmer/execution/parameters.h"

namespace ninfer::models::glimmer {
struct RuntimeTypes {
    using ModelDefinition   = glimmer::ModelDefinition;
    using ModelShard        = glimmer::ModelShard;
    using Parameters        = execution::Parameters;
    using Profile           = execution::ModelProfile;
    // GLIMMER-TODO(frontend): placeholder Qwen frontend; Glimmer needs its own tokenizer/template.
    using Frontend          = qwen::Frontend;
    using PreparedPrompt    = qwen::PreparedPrompt;
    using OutputSession     = models::frontend::OutputSession;
    using PublishedOutput   = models::frontend::PublishedOutput;
    using SequencePlanner   = glimmer::SequencePlanner;
    using SequencePlan      = glimmer::SequencePlan;
    using RequestBasePlan   = glimmer::RequestBasePlan;
    using SequenceHandle    = glimmer::SequenceHandle;
    using CheckpointHandle  = glimmer::CheckpointHandle;
    using CheckpointSummary = glimmer::CheckpointSummary;
    using SourceCandidate   = glimmer::SourceCandidate;
    using ResumeState       = glimmer::ResumeState;
    using ExecutionUnit     = glimmer::ExecutionUnit;
    using ExecutionUnitKind = glimmer::ExecutionUnitKind;
    using ContextProgress   = glimmer::ContextProgress;
    using PendingBatch      = glimmer::PendingBatch;
    using PrefillProgress   = glimmer::PrefillProgress;
    using ReplayProgress    = glimmer::ReplayProgress;
    using CommitResult      = glimmer::CommitResult;
    using DiscardResult     = glimmer::DiscardResult;
    using FinishResult      = glimmer::FinishResult;
    using AbortResult       = glimmer::AbortResult;
    using ExecutionTypes    = glimmer::ExecutionTypes;
    using SessionPlan       = glimmer::SessionPlan;
    using PreparedSession   = glimmer::PreparedSession;
    using RankProgram       = glimmer::RankProgram;
    using Session           = glimmer::Session;
    using SessionEvent      = glimmer::SessionEvent;
    using ControlComplete   = glimmer::ControlComplete;
    using ScoreComplete     = glimmer::ScoreComplete;
    using CacheSessionKey   = models::frontend::PreparedSessionKey;
};
} // namespace ninfer::models::glimmer
