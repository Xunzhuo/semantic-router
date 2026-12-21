package router

import (
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/apicontract"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
)

var decisionRemoteModelsOperation = apicontract.Operation{
	ID:      "listRemoteSystemOneModels",
	Summary: "List a remote System One API's models",
	Description: "Reads the models listing of a System One API at endpoint, in the protocol schema names (vllm-sr/5.0 or systemone/0.2), " +
		"with the key the request carries, the saved deployment's key, or none. A typed key is sent once and never stored, logged or returned. " +
		"listed is false for an endpoint that lists no models.",
	Request:   apicontract.JSONRequest[handlers.SystemOneConnection]("The endpoint, protocol, timeout and authentication"),
	Responses: decisionRemoteResponses(apicontract.JSONResponse[handlers.SystemOneModelsResponse]("The listed models, with what each card says it answers")),
}

var decisionRemoteTestOperation = apicontract.Operation{
	ID:      "testRemoteSystemOneModel",
	Summary: "Ask a remote System One model a test question",
	Description: "Asks model a choice and a noul question through the Router's own client for the connection's protocol, " +
		"and returns its answers and the time the call took. Only the question types the model answers are asked.",
	Request:   apicontract.JSONRequest[handlers.SystemOneTestRequest]("The connection and the model to test"),
	Responses: decisionRemoteResponses(apicontract.JSONResponse[handlers.SystemOneTestResponse]("The answers and the latency")),
}

var decisionRemoteSaveOperation = apicontract.Operation{
	ID:      "saveRemoteSystemOneDeployment",
	Summary: "Save a remote System One API as a decision deployment",
	Description: "Stores a typed key in the instance's key store and declares a provider: systemone deployment that references it, " +
		"once the Router's validator accepts the configuration; then applies it as any save. Nothing uses the deployment " +
		"until the default decision model or a signal is bound to it.",
	Request: apicontract.JSONRequest[handlers.SystemOneSaveRequest]("The connection, the deployment name and model, and declared capabilities"),
	Responses: map[int]apicontract.Response{
		http.StatusOK:                  apicontract.JSONResponse[map[string]any]("Saved and applied, with the Router's warnings"),
		http.StatusAccepted:            apicontract.JSONResponse[map[string]any]("Saved; the runtime applies it after a restart, a rollout or the ConfigMap sync"),
		http.StatusBadRequest:          apicontract.JSONResponse[map[string]any]("An invalid field, or a configuration the Router would refuse"),
		http.StatusForbidden:           apicontract.TextResponse("Read-only mode, or the caller's authorization changed"),
		http.StatusConflict:            apicontract.JSONResponse[map[string]any]("The name is taken, or another configuration change is in progress"),
		http.StatusInternalServerError: apicontract.TextResponse("The configuration could not be read, written or applied"),
		http.StatusServiceUnavailable:  apicontract.JSONResponse[map[string]any]("This instance has no key store it can write"),
	},
}

func decisionRemoteResponses(success apicontract.Response) map[int]apicontract.Response {
	return map[int]apicontract.Response{
		http.StatusOK:             success,
		http.StatusBadRequest:     apicontract.JSONResponse[map[string]any]("An invalid field or a restricted endpoint"),
		http.StatusNotFound:       apicontract.JSONResponse[map[string]any]("The saved deployment whose key was asked for no longer exists"),
		http.StatusBadGateway:     apicontract.JSONResponse[map[string]any]("The API is unreachable, refused the key or the request, or answered with no usable answer"),
		http.StatusGatewayTimeout: apicontract.JSONResponse[map[string]any]("The API did not answer within the timeout"),
	}
}
