package orchestrator

import (
	"reflect"
	"strings"
)

// Deployment contains only set-specific values. Nil inherits the shared service
// definition; a pointer to zero/empty explicitly resets a value.
type Deployment struct {
	KeepResident          *bool              `json:"keep_resident,omitempty" yaml:"keep_resident,omitempty"`
	StartAfterLLM         *bool              `json:"start_after_llm,omitempty" yaml:"start_after_llm,omitempty"`
	AutoAddress           *bool              `json:"auto_address,omitempty" yaml:"auto_address,omitempty"`
	RuntimeOptions        *map[string]string `json:"runtime_options,omitempty" yaml:"runtime_options,omitempty"`
	Host                  *string            `json:"host,omitempty" yaml:"host,omitempty"`
	Endpoint              *string            `json:"endpoint,omitempty" yaml:"endpoint,omitempty"`
	HealthURL             *string            `json:"health_url,omitempty" yaml:"health_url,omitempty"`
	Controller            *string            `json:"controller,omitempty" yaml:"controller,omitempty"`
	BindAddress           *string            `json:"bind_address,omitempty" yaml:"bind_address,omitempty"`
	Port                  *int               `json:"port,omitempty" yaml:"port,omitempty"`
	Container             *string            `json:"container,omitempty" yaml:"container,omitempty"`
	WorkerHost            *string            `json:"worker_host,omitempty" yaml:"worker_host,omitempty"`
	WorkerContainer       *string            `json:"worker_container,omitempty" yaml:"worker_container,omitempty"`
	WorkerMemoryGiB       *float64           `json:"worker_memory_gib,omitempty" yaml:"worker_memory_gib,omitempty"`
	ManagePath            *string            `json:"manage_path,omitempty" yaml:"manage_path,omitempty"`
	StartupMemoryGiB      *float64           `json:"startup_memory_gib,omitempty" yaml:"startup_memory_gib,omitempty"`
	MemoryGiB             *float64           `json:"memory_gib,omitempty" yaml:"memory_gib,omitempty"`
	WorkspaceMemoryGiB    *float64           `json:"workspace_memory_gib,omitempty" yaml:"workspace_memory_gib,omitempty"`
	StartupTimeoutSeconds *int               `json:"startup_timeout_seconds,omitempty" yaml:"startup_timeout_seconds,omitempty"`
	Model                 *string            `json:"model,omitempty" yaml:"model,omitempty"`
	Name                  *string            `json:"name,omitempty" yaml:"name,omitempty"`
}

func (d Deployment) Apply(base Component) Component {
	source, target := reflect.ValueOf(d), reflect.ValueOf(&base).Elem()
	for i := 0; i < source.NumField(); i++ {
		if value := source.Field(i); !value.IsNil() {
			target.FieldByName(source.Type().Field(i).Name).Set(value.Elem())
		}
	}
	return base
}

func deploymentDifference(base, value Component) Deployment {
	var result Deployment
	target, source, defaults := reflect.ValueOf(&result).Elem(), reflect.ValueOf(value), reflect.ValueOf(base)
	for i := 0; i < target.NumField(); i++ {
		name := target.Type().Field(i).Name
		v := source.FieldByName(name)
		if reflect.DeepEqual(v.Interface(), defaults.FieldByName(name).Interface()) {
			continue
		}
		field := reflect.New(v.Type())
		field.Elem().Set(v)
		target.Field(i).Set(field)
	}
	return result
}

func (c Catalog) ResolveComponent(bundleID, componentID string) (Component, bool) {
	bundle, ok := c.Bundle(bundleID)
	if !ok {
		return Component{}, false
	}
	for _, id := range bundle.Components {
		if id == componentID {
			base, exists := c.Component(id)
			component := bundle.Bindings[id].Apply(base).qwenQADModel().runtimeMemoryEstimate()
			component.Name = component.qwenEXL3Label(component.Name)
			component.ModelPresentation = modelPresentation(component)
			return component, exists
		}
	}
	return Component{}, false
}

func (c Catalog) BundleComponents(bundleID string) []Component {
	bundle, ok := c.Bundle(bundleID)
	if !ok {
		return nil
	}
	components := make([]Component, 0, len(bundle.Components))
	for _, id := range bundle.Components {
		component, _ := c.ResolveComponent(bundleID, id)
		components = append(components, component)
	}
	return components
}

func (component Component) DeploymentKey() string {
	if component.Controller == "external" {
		return "external/" + component.Endpoint
	}
	return component.Host + "/" + component.Container
}

// Deployments enumerates actual execution targets, not shared recipes. Place the
// requested set first so it wins when the same container is shared by sets.
func (c Catalog) Deployments(preferred string) []Component {
	var out []Component
	seen := map[string]bool{}
	appendBundle := func(id string) {
		for _, component := range c.BundleComponents(id) {
			key := component.DeploymentKey()
			if !seen[key] {
				seen[key] = true
				out = append(out, component)
			}
		}
	}
	appendBundle(preferred)
	for _, bundle := range c.Bundles {
		if bundle.ID != preferred {
			appendBundle(bundle.ID)
		}
	}
	return out
}

// Migrate only the three legacy duplicates introduced by SparkTalk. Preserve
// edited endpoints and deployment values. Unrelated custom recipes are retained.
func migrateExtraBindings(catalog *Catalog) {
	for _, kind := range []string{"media", "ssh", "collector"} {
		oldID, newID := "worker-extra-"+kind, "extra-"+kind
		oldIndex, baseIndex := -1, -1
		for i, component := range catalog.Components {
			if component.ID == oldID {
				oldIndex = i
			}
			if component.ID == newID {
				baseIndex = i
			}
		}
		if oldIndex < 0 {
			continue
		}
		legacy := componentDefaults(catalog.Components[oldIndex])
		if legacy.ComposeAsset != "compose.extra-"+kind+".yaml" {
			continue
		}
		base := legacy
		if baseIndex >= 0 {
			base = componentDefaults(catalog.Components[baseIndex])
			if base.ComposeAsset != legacy.ComposeAsset || base.ServiceRole() != legacy.ServiceRole() || base.ProgressKind != legacy.ProgressKind {
				continue
			}
		} else {
			base.ID = newID
			base.Name = "Extra " + strings.ToUpper(kind[:1]) + kind[1:]
			if kind == "ssh" {
				base.Name = "Extra SSH"
			}
		}
		// The generated Worker prefix described placement, not a distinct service.
		if strings.EqualFold(legacy.Name, "Worker Extra "+kind) {
			legacy.Name = base.Name
		}
		conflict := false
		for _, bundle := range catalog.Bundles {
			hasOld, hasNew := false, false
			for _, id := range bundle.Components {
				hasOld = hasOld || id == oldID
				hasNew = hasNew || id == newID
			}
			if hasOld && hasNew {
				conflict = true
			}
		}
		if conflict {
			continue
		} // Validation reports duplicate roles; never discard either config.
		for i := range catalog.Bundles {
			bundle := &catalog.Bundles[i]
			for j, id := range bundle.Components {
				if id != oldID {
					continue
				}
				effective := bundle.Bindings[oldID].Apply(legacy)
				if bundle.Bindings == nil {
					bundle.Bindings = map[string]Deployment{}
				}
				bundle.Bindings[newID] = deploymentDifference(base, effective)
				delete(bundle.Bindings, oldID)
				bundle.Components[j] = newID
			}
		}
		if baseIndex < 0 {
			catalog.Components = append(catalog.Components, base)
		}
		catalog.Components = append(catalog.Components[:oldIndex], catalog.Components[oldIndex+1:]...)
	}
}

func componentDefaults(component Component) Component {
	// Migrate only the former built-in Klein profile. Persisted catalogs must
	// receive the measured phase split too; preserve custom reservations.
	if component.ComposeAsset == "compose.flux2.yaml" && component.Model == "flux2-klein-4b-nvfp4" && component.MemoryGiB == 5.25 && component.StartupMemoryGiB == 0 && component.WorkspaceMemoryGiB == 4.5 {
		component.MemoryGiB = 10
		component.StartupMemoryGiB = 3.75
		component.WorkspaceMemoryGiB = 6.5
	}
	if component.Host == "" {
		component.Host = "local"
	}
	if component.Controller == "" {
		component.Controller = "compose"
	}
	if component.Endpoint == "" {
		component.Endpoint = strings.TrimSuffix(strings.TrimSuffix(component.HealthURL, "/health"), "/ready")
	}
	return component
}

// Cold-start fallback for the fixed TP1 QAD recipes, retaining larger user
// reservations. Running QAD budgets use the validated engine receipt and live
// residency in observedBundleBudget; these values are not measured occupancy.
// MTP=0 uses native GDN and omits draft weights/KV.
func (c Component) runtimeMemoryEstimate() Component {
	// The 1214 text-only TP2 run released about 109 GiB on the head.
	// Adjust only the stock budget. Keep custom limits and the worker independent.
	if c.Controller == "ds41-cluster" && c.Model == "DeepSeek-V4.1-Flash-TF" && c.RuntimeOptions["DSV41_VISION"] == "0" && (c.RuntimeOptions["MODEL_VARIANT"] == "official" || c.RuntimeOptions["MODEL_VARIANT"] == "") && c.MemoryGiB == 112 {
		c.MemoryGiB = 110
	}
	if c.ComposeAsset == "compose.flash-next.yaml" && (c.Model == QwenQADOfficial || c.Model == QwenQADAbliterated || c.Model == QwenQADHuihuiLIL) {
		floor := 100.0
		// Keep the conservative Huihui loading fallback until a complete cold
		// loading profile is qualified. Do not derive it by adding independent
		// load/KV/allocator maxima, which overlap in both ownership and time.
		if c.Model == QwenQADHuihuiLIL {
			floor = 108
			// Qualified 512K profile separates its measured serving allocation
			// from the conservative cold loading peak. Other profiles retain
			// their existing fallback until measured independently.
			if c.RuntimeOptions["MAX_MODEL_LEN"] == "524288" && c.RuntimeOptions["MTP_TOKENS"] == "3" && c.StartupMemoryGiB >= 108 {
				floor = 94
			}
		}
		if c.RuntimeOptions["MTP_TOKENS"] == "0" {
			floor = 97
		}
		c.MemoryGiB = max(c.MemoryGiB, floor)
	}
	return c
}
