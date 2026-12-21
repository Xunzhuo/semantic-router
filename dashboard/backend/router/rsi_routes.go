package router

import (
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
	"github.com/vllm-project/semantic-router/dashboard/backend/routerauth"
)

func registerRSIRoutes(mux routeRegistrar, cfg *config.Config, credentials routerauth.CredentialProvider) *handlers.RSIHandler {
	h := handlers.NewRSIHandler(handlers.RSIOptions{
		ConfigPath:   cfg.AbsConfigPath,
		ConfigDir:    cfg.ConfigDir,
		RouterAPIURL: cfg.RouterAPIURL,
		PythonBin:    cfg.PythonPath,
		Readonly:     cfg.ReadonlyMode || !cfg.RuntimeConfigWritable,
		Credentials:  credentials,
	})

	registerRouteFunc(
		mux,
		auth.ProtectedRoute("/api/rsi/status", auth.PermConfigRead, auth.SensitivityOperational, auth.ResourceOwnerConfig, http.MethodGet).
			Describe(http.MethodGet, rsiStatusOperation),
		h.StatusHandler,
	)
	registerRouteFunc(
		mux,
		auth.ProtectedMutationRoute("/api/rsi/run", auth.PermConfigDeploy, "rsi.run", auth.SensitivityOperational, auth.ResourceOwnerConfig, 64<<10, http.MethodPost).
			Describe(http.MethodPost, rsiRunOperation),
		h.RunHandler,
	)
	registerRouteFunc(
		mux,
		auth.ProtectedMutationRoute("/api/rsi/accept", auth.PermConfigDeploy, "rsi.accept", auth.SensitivitySecret, auth.ResourceOwnerConfig, 64<<10, http.MethodPost).
			Describe(http.MethodPost, rsiAcceptOperation),
		h.AcceptHandler,
	)
	registerRouteFunc(
		mux,
		auth.ProtectedMutationRoute("/api/rsi/reject", auth.PermConfigWrite, "rsi.reject", auth.SensitivityOperational, auth.ResourceOwnerConfig, 64<<10, http.MethodPost).
			Describe(http.MethodPost, rsiRejectOperation),
		h.RejectHandler,
	)
	return h
}
