##Parallel Branch-and-Bound Solver





├── Plan and Techniques

│   │

│   ├── **Decomposition Technique**

│   │   └── Exploratory Decomposition

&#x09;	(Different processors will take  upon different subtrees for the exploration, and search simultaneously)

│   │

│   ├── **Search Strategy**

│   │   ├── Initial DFS

│   │   │   └── Fast Incumbent Discovery

│   │   │

│   │   └── Best-First Search

│   │       └── Faster Optimality Proof

│   │

│   ├── Granularity Control (task splitting)

│   │   ├── Cutoff Depth Selection

│   │   └── Work Splitting Policy: Random Polling

│   │

│   ├── Task Distribution

│   │   ├── Local Stack Per Worker

│   │   ├── Cutoff-Depth Splitting

│   │

│   ├── Dynamic Load Balancing

│   │   ├── Work Stealing

│   │   ├── Random Polling

│   │   └── Dynamic Redistribution

│   │

│   └── Shared Incumbent Management

│       ├── Global Best Solution

│       ├── Shared Upper Bound

│       ├── Lock/Synchronization Mechanism

│       └── Global Pruning Support

│

**├── Communication Model**

│   │

**│   ├── Option A: Shared-Memory Architecture**

**│    │   ├── Shared-Address-space Model**

**│   │   ├── Multiprocessing**

**│   │   ├── ProcessPoolExecutor**

**│   │   ├── Shared Variables**

**│   │   └── Shared Task Queues**

**│   │**

**│   └── Option B: Distributed-Memory Architecture**

**│       ├── Message Passing model**

**│       ├── Distributed Task Queues**

**│       └── Remote Incumbent Updates**

│

├── Termination Detection

│   │

│   ├── Shared-Memory System

│   │   ├── Global Active Worker Counter

│   │   ├── Empty Queue Detection

│   │   └── Global Completion Condition

│   │

│   └── Distributed-Memory System

│       └── Dijkstra's Termination Detection Algorithm

│				(Weight sharing)

│

├──  Evaluation techniques

│   │

│   ├── Performance Metrics

│   │   ├── Runtime

│   │   ├── Nodes Explored

│   │   ├── Memory Usage

│   │

│   ├── Overhead Factor; W\_p/W

│   │

│   ├── Parallel Speedup

│   │

│   │       S(p) = T(1) / T(p)

│   │

│   ├── Parallel Efficiency

│   │

│   │       E(p) = S(p) / p

│   │

│   │

│   └── Load Balance Analysis

&#x20;       ├── Processor Utilization

&#x20;       ├── Idle Time

&#x20;       └── Work Distribution Quality















│

├── Serial algorithm Optimization

│   	- tightening variable limits if the tree is seen exploding somewhere

│  		- Reusing work memory from the parent node, instead of initiating fresh solver everytime.

│ 	 	- Use of dynamic search techninques



