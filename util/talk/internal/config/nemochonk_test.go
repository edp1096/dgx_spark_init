package config

import (
	"path/filepath"
	"testing"
)

func TestNanoMigrationAndSwitch(t *testing.T) {
	p := filepath.Join(t.TempDir(), "sparktalk.yaml")
	c, _, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	c.SelectManagedBundle("qwen38fn_exl3")
	startup := c.Runtime.Bundle
	cat := c.Runtime.Catalog
	worker := cat.Hosts["worker"]
	worker.Address = "192.168.100.88"
	cat.Hosts["worker"] = worker
	for i, x := range cat.Components {
		if x.ID == "nemochonk" {
			cat.Components = append(cat.Components[:i], cat.Components[i+1:]...)
			break
		}
	}
	for i, b := range cat.Bundles {
		if b.ID == "nemochonk" {
			cat.Bundles = append(cat.Bundles[:i], cat.Bundles[i+1:]...)
			break
		}
	}
	count := len(cat.Bundles)
	c.Runtime.BuiltinRevision = 53
	c.Normalize()
	c.Normalize()
	if c.Runtime.ActiveBundle != "qwen38fn_exl3" || len(c.Runtime.Catalog.Bundles) != count+1 {
		t.Fatal("migration changed active model or preset count")
	}
	c.SelectManagedBundle("nemochonk")
	if c.Model.ModelType != "mistral5" || c.Model.Endpoint != "http://127.0.0.1:30161" || c.Model.ReasoningEffort != "off" || c.Runtime.Bundle != startup {
		t.Fatalf("unexpected Nano settings %s %s %s", c.Model.ModelType, c.Model.Endpoint, c.Model.ReasoningEffort)
	}
	c.Model.ReasoningEffort = "high"
	if err := Save(p, c); err != nil {
		t.Fatal(err)
	}
	saved, _, err := Load(p)
	if err != nil || saved.Model.ReasoningEffort != "high" {
		t.Fatal("lost explicit effort", err)
	}
}

func TestNanoWorkerUpgrade(t *testing.T) {
	var c Config
	c.Normalize()
	c.SelectManagedBundle("nemochonk")
	c.Model.ReasoningEffort = "high"
	c.Runtime.BuiltinRevision = 54
	for i := range c.Runtime.Catalog.Components {
		x := &c.Runtime.Catalog.Components[i]
		if x.ID == "nemochonk" {
			x.Host = "worker"
			x.Endpoint = "http://192.168.100.60:30161"
			x.HealthURL = x.Endpoint + "/health"
		}
	}
	c.Normalize()
	x, ok := c.Runtime.Catalog.Component("nemochonk")
	if !ok || x.Host != "local" || x.HealthURL != "http://127.0.0.1:30161/health" || c.Model.Endpoint != "http://127.0.0.1:30161" || c.Model.ReasoningEffort != "high" {
		t.Fatal("worker upgrade failed", x.Host, c.Model.Endpoint, c.Model.ReasoningEffort)
	}
}
