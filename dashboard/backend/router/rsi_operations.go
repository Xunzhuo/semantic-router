package router

import (
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/apicontract"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
)

var rsiStatusOperation = apicontract.Operation{
	ID:      "getSelfEvolutionStatus",
	Summary: "Self-Evolution status",
	Description: "Whether the engine can run here (and if not, why), the active recipe, the latest run's progress, " +
		"its proposal and the history of runs and decisions.",
	Responses: map[int]apicontract.Response{
		http.StatusOK: apicontract.JSONResponse[handlers.RSIStatusResponse]("The page's state"),
	},
}

var rsiRunOperation = apicontract.Operation{
	ID:      "runSelfEvolution",
	Summary: "Start a Self-Evolution run",
	Description: "Reads Router Replay's graded answers and the active recipe, and proposes where each decision should " +
		"start on the recipe's ladder. It runs in the background and never changes the configuration.",
	Request: apicontract.JSONRequest[handlers.RSIRunRequest]("The goal and the graded answers a decision needs to move"),
	Responses: map[int]apicontract.Response{
		http.StatusAccepted:           apicontract.JSONResponse[map[string]any]("The run started"),
		http.StatusBadRequest:         apicontract.JSONResponse[map[string]any]("An unknown goal or an out-of-range number of answers"),
		http.StatusForbidden:          apicontract.JSONResponse[map[string]any]("Read-only mode"),
		http.StatusConflict:           apicontract.JSONResponse[map[string]any]("A run is already in progress"),
		http.StatusServiceUnavailable: apicontract.JSONResponse[map[string]any]("The engine can't run here, and why"),
	},
}

var rsiAcceptOperation = apicontract.Operation{
	ID:      "acceptSelfEvolutionProposal",
	Summary: "Accept a Self-Evolution proposal",
	Description: "Applies the latest proposal through the Router's validator, as any configuration save is applied. A " +
		"decision that no longer starts where the proposal found it refuses the whole proposal.",
	Request: apicontract.JSONRequest[handlers.RSIDecisionRequest]("The proposal's id"),
	Responses: map[int]apicontract.Response{
		http.StatusOK:                  apicontract.JSONResponse[map[string]any]("Saved and applied, with the Router's warnings"),
		http.StatusAccepted:            apicontract.JSONResponse[map[string]any]("Saved; the runtime applies it after a restart, a rollout or the ConfigMap sync"),
		http.StatusBadRequest:          apicontract.JSONResponse[map[string]any]("The Router would refuse the change"),
		http.StatusNotFound:            apicontract.JSONResponse[map[string]any]("The proposal is no longer the latest"),
		http.StatusConflict:            apicontract.JSONResponse[map[string]any]("The proposal was decided, or the recipe changed since"),
		http.StatusInternalServerError: apicontract.TextResponse("The configuration could not be read, written or applied"),
	},
}

var rsiRejectOperation = apicontract.Operation{
	ID:      "rejectSelfEvolutionProposal",
	Summary: "Reject a Self-Evolution proposal",
	Request: apicontract.JSONRequest[handlers.RSIDecisionRequest]("The proposal's id"),
	Responses: map[int]apicontract.Response{
		http.StatusOK:       apicontract.JSONResponse[map[string]string]("Recorded"),
		http.StatusNotFound: apicontract.JSONResponse[map[string]any]("The proposal is no longer the latest"),
		http.StatusConflict: apicontract.JSONResponse[map[string]any]("The proposal was already decided"),
	},
}
