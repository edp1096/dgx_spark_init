package orchestrator

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// Recover only the bundled local service. A configured external endpoint
// remains under its owner's control.
func (c *Controller) EnsureSSHWorker(ctx context.Context, bundle, endpoint string) error {
	x, ok := c.Catalog().ResolveSupport(bundle, "extra-ssh")
	if !ok || x.Controller != "compose" || x.ComposeAsset != "compose.extra-ssh.yaml" || !c.local(x) || strings.TrimRight(x.Endpoint, "/") != strings.TrimRight(endpoint, "/") {
		return fmt.Errorf("Extra SSH 연결 주소가 로컬 관리 서비스와 일치하지 않습니다")
	}
	c.sshStartMu.Lock()
	defer c.sshStartMu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	if c.isHealthy(ctx, x) {
		return nil
	}
	if err := c.begin(Operation{Action: "start", ComponentID: x.ID, State: "running", Phase: "Extra SSH 준비", StartedAt: time.Now()}); err != nil {
		return err
	}
	err := c.startAndWaitContext(ctx, x)
	if err != nil {
		c.finishOperation("failed", err.Error())
	} else {
		c.finishOperation("complete", "")
	}
	return err
}
