# system-conduit

Conduit manages complex workflows, coordinating agents, geometry, and LLM operations across distributed system definitions.

system-conduit is a distributed framework designed to orchestrate sophisticated workflows by linking interdependent components—including autonomous agents, geospatial geometry, Language Model (LLM) operations, and network agents—within a cohesive, defined system architecture. It provides the necessary infrastructure and components to manage dynamic, multi-agent processes spanning defined system boundaries.

## Features

*   **Distributed Workflow Management:** Coordinates complex workflows by managing the interactions between different components (agents, geometry tools, LLMs) in a synchronized manner.
*   **Agent Coordination:** Manages the orchestration and communication of multiple system agents to achieve overarching goals.
*   **LLM Integration:** Provides specific modules for managing LLM operations, including parameter management, prompt guidance, and result handling.
*   **Geometric Operations:** Includes tools for managing and evaluating geometry-based artifacts and motion components.
*   **Network Routing:** Implements agent transport, connection handling, and routing capabilities for distributed interactions.
*   **System Definitions:** Structures the system using declarative infrastructure definitions (Terraform) and structured configuration files.
*   **Core Utilities:** Offers fundamental tools for error handling, state management (lockdiff), core architectural definitions, and metrics calculation for system monitoring.

## Setup and Installation

This project leverages Terraform for defining the core infrastructure and contains a structured set of Python modules that handle agents, networking, geometry, and LLM interaction.

### Prerequisites

*   Terraform installed and configured.
*   Python 3.x environment.

### Installation Steps

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/thedungeater129/system-conduit.git
    cd system-conduit
    ```

2.  **Configure Infrastructure:**
    Before running the operational scripts, define the required infrastructure using the Terraform configuration files. Ensure your environment variables and configuration files (e.g., `.tfvars`) are set correctly.
    ```bash
    # Example: Initialize Terraform (if required to provision resources)
    terraform init

    # Plan the infrastructure requirements
    terraform plan
    ```

3.  **Environment Setup:**
    Set up the required Python virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```

4.  **Execute Core Logic:**
    Run the entry point script to initiate workflow execution or agent processes.
    ```bash
    python src/cli_entry.py [command arguments]
    ```

## Architecture Overview

The system-conduit is built upon a layered architecture facilitating cross-domain communication:

*   **Infrastructure Layer:** Defined by Terraform files (`infrastructure.tf`, `terraform_config.tf`) which manage the underlying distributed resources.
*   **Core Layer (`src/core`):** Contains the essential architectural components, including state management (`lockdiff.py`), workflow metadata (`workflow_metadata.py`), system shutdown management, and generalized skills/tools library, tying the distributed operations together.
*   **Agent & Networking Layer (`src/network`, `src/llm`):** Manages agent communication (`agenttransport.py`, `callback_handler.py`), data flow, backend mechanisms (`podman_backend.py`), and LLM specific operations (e.g., `ollama_params_manager.py`, `promptise_guide.py`).
*   **Geometry Layer (`src/geometry`):** Manages spatial reasoning, motion artifacts, and geometric operations necessary for complex task execution and state representation.
*   **API Layer (`src/api`):** Provides structured endpoints for external interaction and agent delegation (`endpoint_store.py`, `delegation_writer.py`).