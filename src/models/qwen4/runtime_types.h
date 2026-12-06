#pragma once

#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/program/program.h"
#include "models/qwen4/session/session.h"

namespace ninfer::models::qwen4 {

struct RuntimeTypes {
    using ModelDefinition   = qwen4::ModelDefinition;
    using ModelShard        = qwen4::ModelShard;
    using Parameters        = execution::Parameters;
    using Profile           = execution::ModelProfile;
    using Frontend          = qwen::Frontend;
    using PreparedPrompt    = qwen::PreparedPrompt;
    using OutputSession     = models::frontend::OutputSession;
    using PublishedOutput   = models::frontend::PublishedOutput;
    using SequencePlan      = ExecutionPlan;
    using SessionPlan       = qwen4::SessionPlan;
    using ExecutionTypes    = qwen4::ExecutionTypes;
    using RankProgram       = qwen4::RankProgram;
    using Session           = qwen4::Session;
    using PreparedSession   = qwen4::PreparedSession;
    using ContextDemand     = qwen4::ContextDemand;
    using ContextAssessment = qwen4::ContextAssessment;
    using ContextReleaseSet = qwen4::ContextReleaseSet;
    using RequestBasePlan   = qwen4::RequestBasePlan;
    using SequenceHandle    = qwen4::SequenceHandle;
    using CheckpointHandle  = qwen4::CheckpointHandle;
    using CheckpointSummary = qwen4::CheckpointSummary;
    using SourceCandidate   = qwen4::SourceCandidate;
    using ResumeState       = qwen4::ResumeState;
    using ExecutionUnit     = qwen4::ExecutionUnit;
    using ExecutionUnitKind = qwen4::ExecutionUnitKind;
    using ContextProgress   = qwen4::ContextProgress;
    using PendingBatch      = qwen4::PendingBatch;
    using PrefillProgress   = qwen4::PrefillProgress;
    using ReplayProgress    = qwen4::ReplayProgress;
    using ControlComplete   = qwen4::ControlComplete;
    using ScoreComplete     = qwen4::ScoreComplete;
    using SessionEvent      = qwen4::SessionEvent;
    using CommitResult      = qwen4::CommitResult;
    using DiscardResult     = qwen4::DiscardResult;
    using FinishResult      = qwen4::FinishResult;
    using AbortResult       = qwen4::AbortResult;
    using CacheSessionKey   = models::frontend::PreparedSessionKey;
};

} // namespace ninfer::models::qwen4
