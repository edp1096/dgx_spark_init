package orchestrator

import (
	"embed"
	"encoding/json"
	"fmt"
	"net"
	"net/url"
	"regexp"
	"strings"
)

//go:embed all:assets
var assets embed.FS

type Host struct {
	Address          string  `json:"address,omitempty" yaml:"address,omitempty"`
	User             string  `json:"user,omitempty" yaml:"user,omitempty"`
	Port             int     `json:"port,omitempty" yaml:"port,omitempty"`
	IdentityFile     string  `json:"identity_file,omitempty" yaml:"identity_file,omitempty"`
	DataDir          string  `json:"data_dir,omitempty" yaml:"data_dir,omitempty"`
	ModelCache       string  `json:"model_cache,omitempty" yaml:"model_cache,omitempty"`
	MemoryReserveGiB float64 `json:"memory_reserve_gib,omitempty" yaml:"memory_reserve_gib,omitempty"`
}

type Component struct {
	ModelPresentation *ModelPresentation `json:"model_presentation,omitempty" yaml:"-"`
	KeepResident      bool               `json:"keep_resident,omitempty" yaml:"keep_resident,omitempty"`
	StartAfterLLM     bool               `json:"start_after_llm,omitempty" yaml:"start_after_llm,omitempty"`
	AutoAddress       bool               `json:"auto_address,omitempty" yaml:"auto_address,omitempty"`
	RuntimeOptions    map[string]string  `json:"runtime_options,omitempty" yaml:"runtime_options,omitempty"`
	Host              string             `json:"host" yaml:"host"`
	Controller        string             `json:"controller" yaml:"controller"`
	Endpoint          string             `json:"endpoint" yaml:"endpoint"`
	BindAddress       string             `json:"bind_address,omitempty" yaml:"bind_address,omitempty"`
	Port              int                `json:"port,omitempty" yaml:"port,omitempty"`
	WorkerHost        string             `json:"worker_host,omitempty" yaml:"worker_host,omitempty"`
	WorkerContainer   string             `json:"worker_container,omitempty" yaml:"worker_container,omitempty"`
	WorkerMemoryGiB   float64            `json:"worker_memory_gib,omitempty" yaml:"worker_memory_gib,omitempty"`
	ManagePath        string             `json:"manage_path,omitempty" yaml:"manage_path,omitempty"`

	ID                    string  `json:"id" yaml:"id"`
	Name                  string  `json:"name" yaml:"name"`
	Role                  string  `json:"role" yaml:"role"`
	Container             string  `json:"container" yaml:"container"`
	HealthURL             string  `json:"health_url" yaml:"health_url"`
	Model                 string  `json:"model,omitempty" yaml:"model,omitempty"`
	StartupMemoryGiB      float64 `json:"startup_memory_gib,omitempty" yaml:"startup_memory_gib,omitempty"`
	MemoryGiB             float64 `json:"memory_gib" yaml:"memory_gib"`
	WorkspaceMemoryGiB    float64 `json:"workspace_memory_gib,omitempty" yaml:"workspace_memory_gib,omitempty"`
	StartupTimeoutSeconds int     `json:"startup_timeout_seconds" yaml:"startup_timeout_seconds"`
	ComposeAsset          string  `json:"compose_asset" yaml:"compose_asset"`
	ProgressKind          string  `json:"progress_kind" yaml:"progress_kind"`
}

type Bundle struct {
	DisabledSupport []string              `json:"disabled_support,omitempty" yaml:"disabled_support,omitempty"`
	WorkloadSwap    bool                  `json:"workload_swap,omitempty" yaml:"workload_swap,omitempty"`
	StartSupport    bool                  `json:"start_support,omitempty" yaml:"start_support,omitempty"`
	Bindings        map[string]Deployment `json:"bindings,omitempty" yaml:"bindings,omitempty"`
	ID              string                `json:"id" yaml:"id"`
	Name            string                `json:"name" yaml:"name"`
	Description     string                `json:"description" yaml:"description"`
	ModelType       string                `json:"model_type" yaml:"model_type"`
	ModelID         string                `json:"model_id" yaml:"model_id"`
	ContextTokens   int                   `json:"context_tokens" yaml:"context_tokens"`
	Components      []string              `json:"components" yaml:"components"`
	MemoryGiB       float64               `json:"memory_gib" yaml:"memory_gib"`
}

type Catalog struct {
	Network     *AutoNetwork    `json:"network,omitempty" yaml:"network,omitempty"`
	Hosts       map[string]Host `json:"hosts" yaml:"hosts"`
	Components  []Component     `json:"components" yaml:"components"`
	Bundles     []Bundle        `json:"bundles" yaml:"bundles"`
	byComponent map[string]Component
	byBundle    map[string]Bundle
}

func LoadCatalog() (Catalog, error) {
	data, err := assets.ReadFile("assets/catalog.json")
	if err != nil {
		return Catalog{}, err
	}
	var catalog Catalog
	if err := json.Unmarshal(data, &catalog); err != nil {
		return Catalog{}, fmt.Errorf("parse embedded runtime catalog: %w", err)
	}
	MigrateEmbeddingPlacement(&catalog)
	return ValidateCatalog(catalog)
}

var identifier = regexp.MustCompile(`^[a-z0-9][a-z0-9_-]*$`)

func ValidateCatalog(catalog Catalog) (Catalog, error) {
	// Do not mutate configuration snapshots or a controller catalog while rebuilding indexes.
	data, err := json.Marshal(catalog)
	if err != nil {
		return Catalog{}, err
	}
	var copy Catalog
	if err := json.Unmarshal(data, &copy); err != nil {
		return Catalog{}, err
	}
	catalog = copy
	NormalizeRuntimeIdentities(&catalog)
	migrateExtraBindings(&catalog)

	if len(catalog.Bundles) == 0 {
		return Catalog{}, fmt.Errorf("at least one bundle is required")
	}
	if catalog.Hosts == nil {
		catalog.Hosts = map[string]Host{"local": {}}
	}
	for id, host := range catalog.Hosts {
		if !identifier.MatchString(id) || host.Port < 0 || host.Port > 65535 || host.MemoryReserveGiB < 0 {
			return Catalog{}, fmt.Errorf("invalid host %q", id)
		}
		if host.Address != "" && (strings.HasPrefix(host.Address, "-") || strings.ContainsAny(host.Address, " \t\r\n@/")) {
			return Catalog{}, fmt.Errorf("invalid host address %q", id)
		}
		if host.User != "" && !regexp.MustCompile(`^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$`).MatchString(host.User) {
			return Catalog{}, fmt.Errorf("invalid SSH user %q", id)
		}
	}
	catalog.byComponent = make(map[string]Component, len(catalog.Components))
	physical := map[string]string{}
	for i, component := range catalog.Components {
		component.ManagePath = "" // legacy input is accepted but never used at runtime
		component = componentDefaults(component)
		component.Name = RuntimeDisplayName(component.ID, component.Name)
		component.ModelPresentation = modelPresentation(component)
		if !identifier.MatchString(component.ID) || component.Name == "" || component.MemoryGiB < 0 || component.WorkerMemoryGiB < 0 {
			return Catalog{}, fmt.Errorf("invalid runtime component %q", component.ID)
		}
		if _, exists := catalog.byComponent[component.ID]; exists {
			return Catalog{}, fmt.Errorf("duplicate runtime component %q", component.ID)
		}
		if err := validateDeployment(catalog, component); err != nil {
			return Catalog{}, err
		}
		if component.Controller != "external" {
			key := component.Host + "/" + component.Container
			if other, ok := physical[key]; ok {
				return Catalog{}, fmt.Errorf("components %q and %q share a container; reuse one component ID", other, component.ID)
			}
			physical[key] = component.ID
		}
		catalog.Components[i] = component
		catalog.byComponent[component.ID] = component
	}
	catalog.byBundle = make(map[string]Bundle, len(catalog.Bundles))
	for i, bundle := range catalog.Bundles {
		bundle.Name = RuntimeDisplayName(bundle.ID, bundle.Name)
		switch bundle.Name {
		case "Qwen 27B 세트":
			bundle.Name = "Qwen 27B"
		case "Flash-Next 세트":
			bundle.Name = "Flash-Next"
		case "Flash-Next EXL3 세트":
			bundle.Name = "Flash-Next EXL3"
		case "GLM 5.3 Flash EXL3 + 워커 Extra":
			bundle.Name = "GLM 5.3 Flash EXL3"
		}

		for id, binding := range bundle.Bindings {
			binding.ManagePath = nil
			bundle.Bindings[id] = binding
		}
		if !identifier.MatchString(bundle.ID) || bundle.Name == "" || len(bundle.Components) == 0 {
			return Catalog{}, fmt.Errorf("invalid runtime bundle %q", bundle.ID)
		}
		if _, exists := catalog.byBundle[bundle.ID]; exists {
			return Catalog{}, fmt.Errorf("duplicate bundle %q", bundle.ID)
		}
		bundle.MemoryGiB = 0
		seen := map[string]bool{}
		roles := map[string]bool{}
		deployments := map[string]string{}
		for _, id := range bundle.Components {
			component, exists := catalog.byComponent[id]
			if !exists || seen[id] {
				return Catalog{}, fmt.Errorf("bundle %q: unknown or duplicate component %q", bundle.ID, id)
			}
			component = bundle.Bindings[id].Apply(component).qwenQADModel()
			bundle.updateQwenEXL3Label(component)
			if component.ComposeAsset == "compose.flash-next.yaml" {
				bundle.ModelID = component.Model
			}
			if err := validateDeployment(catalog, component); err != nil {
				return Catalog{}, fmt.Errorf("bundle %q: %w", bundle.ID, err)
			}
			if component.Controller != "external" {
				key := component.DeploymentKey()
				if other, ok := deployments[key]; ok {
					return Catalog{}, fmt.Errorf("bundle %q: %s and %s share a container", bundle.ID, other, id)
				}
				deployments[key] = id
			}
			seen[id] = true
			role := component.ServiceRole()
			if roles[role] {
				return Catalog{}, fmt.Errorf("bundle %q: duplicate role %q", bundle.ID, role)
			}
			roles[role] = true
			if component.Controller != "external" && component.IsModelService() {
				bundle.MemoryGiB += component.runtimeMemoryEstimate().MemoryGiB + component.WorkerMemoryGiB
			}
		}
		for id := range bundle.Bindings {
			if !seen[id] {
				return Catalog{}, fmt.Errorf("bundle %q: binding references non-member %q", bundle.ID, id)
			}
		}
		if !roles["llm"] || bundle.ModelID == "" || bundle.ModelType == "" {
			return Catalog{}, fmt.Errorf("bundle %q: model profile is required", bundle.ID)
		}
		if bundle.WorkloadSwap {
			qualified := false
			for _, id := range bundle.Components {
				x := bundle.Bindings[id].Apply(catalog.byComponent[id])
				if x.ServiceRole() == "llm" && (x.Controller == "ds41-cluster" || x.ComposeAsset == "compose.nemochonk.yaml" || x.ComposeAsset == "compose.gemma4-26b-a4b.yaml" || x.ComposeAsset == "compose.flash-next.yaml" || x.ComposeAsset == "compose.qwen-fp4-local.yaml" || x.ComposeAsset == "compose.qwen38fn_exl3.yaml" || x.ComposeAsset == "compose.qwen38fn_exl3_q4.yaml") {
					qualified = true
				}
			}
			if !qualified {
				return Catalog{}, fmt.Errorf("workload swap requires a qualified runtime with local auxiliary services")
			}
			groups := map[string]float64{}
			resident := 0.0
			for _, id := range bundle.Components {
				if group := workloadGroup(id); group != "" {
					x := bundle.Bindings[id].Apply(catalog.byComponent[id])
					if x.IsSupport() && (x.Controller != "compose" || (x.Host != "" && x.Host != "local")) {
						continue
					}
					if x.Controller != "compose" || (x.Host != "" && x.Host != "local") {
						return Catalog{}, fmt.Errorf("workload swap requires local managed %s", id)
					}
					if x.KeepResident {
						fixed := residentWorkloadMemory(x)
						resident += fixed
						groups[group] += workloadAdditionalMemory(x, fixed)
					} else {
						groups[group] += x.MemoryGiB
					}
					if x.IsModelService() {
						bundle.MemoryGiB -= x.MemoryGiB
					}
				}
			}
			bundle.MemoryGiB += resident + maxWorkloadBudget(groups)
		}
		catalog.Bundles[i] = bundle
		catalog.byBundle[bundle.ID] = bundle
	}
	return catalog, nil
}

func (c Component) ServiceRole() string {
	if c.Role != "tool" {
		return c.Role
	}
	switch c.ComposeAsset {
	case "compose.extra-embedding.yaml":
		return "embedding"
	case "compose.extra-digitizer.yaml":
		return "digitizer"
	case "compose.extra-documents.yaml":
		return "documents"
	case "compose.extra-media.yaml":
		return "media"
	case "compose.extra-ssh.yaml":
		return "ssh"
	case "compose.extra-collector.yaml":
		return "collector"
	}
	return c.ID
}

func (c Catalog) Component(id string) (Component, bool) {
	component, ok := c.byComponent[id]
	return component, ok
}

func (c Catalog) Bundle(id string) (Bundle, bool) {
	bundle, ok := c.byBundle[id]
	return bundle, ok
}

func composeAsset(name string) ([]byte, error) {
	return assets.ReadFile("assets/" + name)
}

func validateDeployment(catalog Catalog, component Component) error {
	if component.KeepResident && (component.Controller != "compose" || (component.Host != "" && component.Host != "local" && component.ServiceRole() != "embedding") || (component.Role != "image" && component.Role != "asr" && component.Role != "tts" && component.ServiceRole() != "embedding")) {
		return fmt.Errorf("component %q: keep_resident requires a local managed image, ASR, TTS or a managed embedding service", component.ID)
	}
	if component.ServiceRole() == "embedding" && component.Controller == "compose" && component.Host != "local" && component.Host != "" {
		ip := net.ParseIP(component.BindAddress)
		if ip == nil || !ip.IsGlobalUnicast() {
			return fmt.Errorf("component %q: remote embedding must bind to a specific worker IP", component.ID)
		}
	}
	if err := validateRecipeOptions(component); err != nil {
		return err
	}
	if component.WorkspaceMemoryGiB < 0 || component.StartupMemoryGiB < 0 || component.MemoryGiB < 0 || component.WorkerMemoryGiB < 0 || component.StartupTimeoutSeconds < 0 {
		return fmt.Errorf("component %q: invalid memory/timeout", component.ID)
	}

	if _, exists := catalog.Hosts[component.Host]; !exists {
		return fmt.Errorf("component %q: unknown host %q", component.ID, component.Host)
	}
	for _, endpoint := range []string{component.Endpoint, component.HealthURL} {
		u, err := url.Parse(endpoint)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Hostname() == "" || u.User != nil || u.Fragment != "" {
			return fmt.Errorf("component %q: invalid API/health URL", component.ID)
		}
	}
	switch component.Role {
	case "llm", "image", "asr", "tts", "tool", "media", "ssh", "collector":
	default:
		return fmt.Errorf("component %q: invalid role", component.ID)
	}
	switch component.Controller {
	case "compose":
		if _, err := composeAsset(component.ComposeAsset); err != nil {
			return fmt.Errorf("component %q: unknown compose recipe", component.ID)
		}
	case "glm53-cluster", "glm53-fp4-cluster", "ds41-cluster":
		if component.WorkerContainer == "" || component.WorkerHost == component.Host {
			return fmt.Errorf("component %q: cluster requires a distinct worker", component.ID)
		}
		if _, ok := catalog.Hosts[component.WorkerHost]; !ok {
			return fmt.Errorf("component %q: unknown worker", component.ID)
		}
	case "external":
	default:
		return fmt.Errorf("component %q: unknown controller", component.ID)
	}
	if component.Controller != "external" {
		if !regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9_.-]*$`).MatchString(component.Container) {
			return fmt.Errorf("component %q: invalid container", component.ID)
		}

	}
	if component.Port < 0 || component.Port > 65535 || strings.ContainsAny(component.BindAddress, "\r\n$") {
		return fmt.Errorf("component %q: invalid published address/port", component.ID)
	}

	return nil
}

func (c Component) isCluster() bool {
	return c.Controller == "glm53-cluster" || c.Controller == "glm53-fp4-cluster" || c.Controller == "ds41-cluster"
}
