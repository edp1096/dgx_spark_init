package config

import "sparktalk/internal/orchestrator"

// Make the shared extractor available to saved catalogs without replacing an
// existing deployment or adding it to any model set's startup membership.
func (c *Config) ensureDigitizerSupport() {
	if c.Runtime.Catalog == nil {
		return
	}
	for _, component := range c.Runtime.Catalog.Components {
		if component.ID == "extra-digitizer" {
			return
		}
	}
	if _, ok := c.Runtime.Catalog.Hosts["local"]; !ok {
		return
	}
	defaults, err := orchestrator.LoadCatalog()
	if err != nil {
		return
	}
	if component, ok := defaults.Component("extra-digitizer"); ok {
		c.Runtime.Catalog.Components = append(c.Runtime.Catalog.Components, component)
	}
}
