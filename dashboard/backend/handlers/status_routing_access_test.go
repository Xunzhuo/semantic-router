package handlers

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func routingAccessOf(status SystemStatus) (ServiceStatus, bool) {
	for _, service := range status.Services {
		if service.Name == "Routing access" {
			return service, true
		}
	}
	return ServiceStatus{}, false
}

// A ready Router without Envoy and without a routing URL is healthy: routing
// access is listed as not configured, outside the services the headline
// counts, and records no history.
func TestADeploymentWithoutEnvoyIsNotDegradedForIt(t *testing.T) {
	var ready atomic.Bool
	ready.Store(true)
	router := fakeReadinessRouter(t, &ready)
	status, ok := collectDirectStatus(context.Background(), "", router.URL, "", "")
	if !ok || status.Overall != "healthy" {
		t.Fatalf("overall %q (ok=%v), want healthy", status.Overall, ok)
	}
	if access, listed := routingAccessOf(status); listed {
		t.Fatalf("routing access counted as a service: %+v", access)
	}
	if len(status.NotConfigured) != 1 || status.NotConfigured[0].Status != "not_configured" || status.NotConfigured[0].Message == "" {
		t.Fatalf("not configured = %+v", status.NotConfigured)
	}
	for _, observation := range statusObservations(status.Services) {
		if observation.Service == "Routing access" {
			t.Fatal("a check the deployment does not configure was recorded in the history")
		}
	}
}

// A routing URL is checked for reachability: a listener that answers, even
// with 401 to a probe without its key, gives routing access; one that does
// not answer degrades the deployment.
func TestRoutingAccessIsCheckedAtTheRoutingURL(t *testing.T) {
	var ready atomic.Bool
	ready.Store(true)
	router := fakeReadinessRouter(t, &ready)
	listener := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Errorf("probe path %q", r.URL.Path)
		}
		w.WriteHeader(http.StatusUnauthorized)
	}))
	t.Cleanup(listener.Close)

	for _, test := range []struct {
		name, routingURL, overall string
		healthy                   bool
	}{
		{"answering listener", listener.URL, "healthy", true},
		{"silent listener", closedHTTPAddress(t), "degraded", false},
	} {
		status, _ := collectDirectStatus(context.Background(), "", router.URL, "", test.routingURL)
		access, listed := routingAccessOf(status)
		if !listed || access.Healthy != test.healthy || status.Overall != test.overall || len(status.NotConfigured) != 0 {
			t.Errorf("%s: access %+v listed=%v overall %q", test.name, access, listed, status.Overall)
		}
	}
}
