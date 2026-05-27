# Agentic Accelerator Design

An Agentic AI Framework for Accelerator Lattice Design.

It utilizes the [Academy](https://github.com/academy-agents/academy) package to deploy agents across distributed and federated resources.

## Conceptual Workflow

### Optimization Only

1. User prompts the optimization problem, with a defined lattice template
2. Agent generates a VOCS file and select the optimizer package accordingly
3. Agent initiates the job on cluster / federated computing resource, through academy & globus compute
4. Agent retrieves the result, report, and iterate if necessary.

### Full / Iterative Design

1. User prompt
2. LLM parses the input, convert that into a Json/Yaml optimization config with
3. LLM proposes a lattice structure with
4. LLM agent generates a simulation template with the basic lattice configuration
   1. Extension
5. LLM generates a VOCS config for the inner loop optimization
6. Agent initiates the job on cluster / federated computing resource, through academy & globus compute
7. Retrieves the result, in JSON + raw data format, store locally or in a database
8. Analyze the existing result, start new configurations

## Conceptual Structure and Interfaces for Implementation

### Minimal Usage Implementation

1. Unified LLM Agent inference interfaces with LangChain, LiteLLM
2. Stateful agent & orechestration with [Academy](https://github.com/academy-agents)
3. Generate simulation templates, validate (For demo, use simulation models built in [Cheetah](https://github.com/desy-ml/cheetah)), move on to [PALS](https://github.com/pals-project/pals) standard later
4. Generate optimization template according to [Xopt](https://github.com/xopt-org/Xopt) VOCS, validate
