"""
MPI Parallel Solver - Distributed-memory Branch-and-Bound algorithm
"""

import time
import random
from typing import Tuple, Optional, List
import numpy as np

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

from .bb_node import BBNode, NodeQueue
from .bb_algorithm import BranchAndBoundSolver
from .mps_loader import MIProblem

# MPI Message Tags
TAG_INCUMBENT = 1
TAG_STEAL_REQUEST = 2
TAG_STEAL_RESPONSE = 3
TAG_TOKEN = 4
TAG_TERMINATE = 5
TAG_PROGRESS = 6


def split_nodes(queue: NodeQueue, max_nodes: int = 5) -> List[BBNode]:
    """
    Extracts up to max_nodes from the queue for work stealing.
    Preserves owner's best nodes while handing off less promising subtrees to thieves.
    """
    extracted = []
    if queue.size() <= 1:
        return extracted
    
    num_to_steal = min(max_nodes, queue.size() // 2)
    if num_to_steal == 0:
        return extracted
        
    if queue.use_dfs:
        # DFS LIFO: extract from bottom of stack (shallowest/oldest subtrees)
        # These represent larger regions of the tree, providing substantial work
        for _ in range(num_to_steal):
            if len(queue.nodes) > 1:
                extracted.append(queue.nodes.pop(0))
    else:
        # Best-first: extract less promising nodes (largest bounds)
        # at the end of the heap to keep the best bounds local.
        # Sort queue nodes by lower bound descending
        queue.nodes.sort(key=lambda t: t[0], reverse=True)
        for _ in range(num_to_steal):
            if len(queue.nodes) > 1:
                _, _, node = queue.nodes.pop(0)
                extracted.append(node)
        # Rebuild the heap structure
        import heapq
        heapq.heapify(queue.nodes)
        
    return extracted


class MPIBranchAndBoundSolver:
    
    def __init__(self, problem: MIProblem, verbose: bool = True):
        if MPI is None:
            raise ImportError("mpi4py is required to run the MPI parallel solver. Please install it.")
            
        self.problem = problem
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        
        # Solver instance (only Rank 0 prints details to avoid console noise)
        self.solver = BranchAndBoundSolver(problem, verbose=(verbose and self.rank == 0))
        self.queue = NodeQueue(use_dfs=False)
        self.verbose = verbose
        
        # State tracking
        self.incumbent = float('inf')
        self.incumbent_solution = None
        self.has_incumbent = False
        
        # Dijkstra's Token Ring Termination Detection State
        self.color = 'white'          # Process color: 'white' or 'black'
        self.idle = False             # Process activity state
        self.has_token = (self.rank == 0) # Rank 0 starts with the token
        self.token_color = 'white'    # Token color: 'white' or 'black'
        self.termination_sent = False
        
        # P2P Work Stealing State
        self.request_active = False
        self.steal_target = -1
        self.steal_attempts = 0
        self.incumbent_requests = []  # Tracks non-blocking isend handles
        
        # Asynchronous Progress Tracking State
        if self.rank == 0:
            self.rank_stats = {r: (0, 0, float('inf')) for r in range(self.size)}
            self.last_print_time = 0.0
        self.last_stats_send_time = 0.0
        self.last_stats_send_nodes = 0
        self.last_stats_req = None
        
    def _broadcast_incumbent(self):
        """Broadcasts new incumbent objective and solution to all ranks using non-blocking isend."""
        self.incumbent_requests = [req for req in self.incumbent_requests if not req.Test()]
        data = (self.incumbent, self.incumbent_solution)
        for r in range(self.size):
            if r != self.rank:
                req = self.comm.isend(data, dest=r, tag=TAG_INCUMBENT)
                self.incumbent_requests.append(req)

    def _initiate_work_stealing(self):
        """Starving process requests nodes from a random neighbor rank."""
        if self.size <= 1:
            return
            
        self.steal_target = random.choice([r for r in range(self.size) if r != self.rank])
        self.comm.send(None, dest=self.steal_target, tag=TAG_STEAL_REQUEST)
        self.request_active = True

    def _handle_steal_request(self, requester: int):
        """Responds to a steal request. Sends nodes if queue is large enough, else rejects."""
        nodes = split_nodes(self.queue, max_nodes=5)
        if nodes:
            self.comm.send(nodes, dest=requester, tag=TAG_STEAL_RESPONSE)
            # Dijkstra's rule: if rank passes work to a lower rank, it must paint itself black
            if self.rank > requester:
                self.color = 'black'
        else:
            self.comm.send(None, dest=requester, tag=TAG_STEAL_RESPONSE)

    def _handle_steal_response(self, source: int, nodes: Optional[List[BBNode]]):
        """Process incoming steal response."""
        if source != self.steal_target:
            return
            
        self.request_active = False
        if nodes is not None and len(nodes) > 0:
            for node in nodes:
                self.queue.push(node)
            self.steal_attempts = 0
            self.idle = False
        else:
            # Request was rejected. Increment attempts to detect overall cluster starvation.
            self.steal_attempts += 1
            if self.steal_attempts >= self.size * 2:
                self.idle = True

    def _handle_token(self, token_data: Tuple[str, int]):
        """Receives termination token ring status."""
        self.has_token = True
        self.token_color, _ = token_data

    def _process_termination_token(self):
        """Runs the token pass or triggers final termination."""
        if not self.has_token or not self.idle:
            return
            
        # Rank 0 completes the token loop or initiates
        if self.rank == 0:
            if self.token_color == 'white' and self.color == 'white':
                # Global termination confirmed!
                self.termination_sent = True
                for r in range(1, self.size):
                    self.comm.send(None, dest=r, tag=TAG_TERMINATE)
            else:
                # Token returned black. Reset to white and loop again.
                self.token_color = 'white'
                self.color = 'white'
                self.comm.send(('white', 0), dest=1, tag=TAG_TOKEN)
                self.has_token = False
        else:
            # Ranks 1 to P-1 pass the token down the ring
            next_color = 'black' if (self.color == 'black' or self.token_color == 'black') else 'white'
            dest = (self.rank + 1) % self.size
            self.comm.send((next_color, 0), dest=dest, tag=TAG_TOKEN)
            self.has_token = False
            self.color = 'white' # Reset local color to white

    def _check_mpi_messages(self):
        """Checks for non-blocking incoming messages."""
        status = MPI.Status()
        while self.comm.Iprobe(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status):
            source = status.Get_source()
            tag = status.Get_tag()
            
            data = self.comm.recv(source=source, tag=tag)
            
            if tag == TAG_INCUMBENT:
                remote_incumbent, remote_solution = data
                if remote_incumbent < self.incumbent:
                    self.incumbent = remote_incumbent
                    self.incumbent_solution = remote_solution
                    self.solver.incumbent = remote_incumbent
                    self.solver.incumbent_solution = remote_solution
                    self.solver.has_incumbent = True
                    if self.rank == 0:
                        print(f"  → New incumbent: {remote_incumbent:.6f} (found by Rank {source})", flush=True)
                    
            elif tag == TAG_STEAL_REQUEST:
                self._handle_steal_request(source)
                
            elif tag == TAG_STEAL_RESPONSE:
                self._handle_steal_response(source, data)
                
            elif tag == TAG_TOKEN:
                self._handle_token(data)
                
            elif tag == TAG_TERMINATE:
                self.termination_sent = True
                break
                
            elif tag == TAG_PROGRESS:
                if self.rank == 0:
                    self.rank_stats[source] = data

    def solve(self, time_limit: Optional[float] = None) -> Tuple[float, Optional[np.ndarray], int, float]:
        """Main MPI-cooperative solve loop."""
        start_time = time.time()
        
        # Rank 0 solves the root relaxation and performs initial bootstrap split
        if self.rank == 0:
            if self.verbose:
                print(f"Rank 0 initiating Bootstrap tree partitioning across {self.size} processes...")
                
            root = self.solver._create_node(
                self.problem.col_lower.copy(),
                self.problem.col_upper.copy(),
                depth=0
            )
            
            if root is None:
                # Problem is infeasible at root
                self.termination_sent = True
                for r in range(1, self.size):
                    self.comm.send(None, dest=r, tag=TAG_STEAL_RESPONSE)
            else:
                self.queue.push(root)
                
                # Perform bootstrap BFS steps locally until we have enough nodes to split
                bootstrap_limit = self.size * 2
                bootstrap_steps = 0
                max_bootstrap_steps = 500  # Cap the bootstrap phase to prevent infinite sequential search
                while self.queue.size() < bootstrap_limit and not self.queue.is_empty() and bootstrap_steps < max_bootstrap_steps:
                    self.solver.solve_step(self.queue)
                    bootstrap_steps += 1
                    
                if self.verbose:
                    print(f"Bootstrap tree partitioning complete: generated {self.queue.size()} nodes in {bootstrap_steps} steps.", flush=True)
                    
                if self.queue.is_empty() and self.solver.incumbent != float('inf'):
                    # Successfully solved during bootstrap
                    self.incumbent = self.solver.incumbent
                    self.incumbent_solution = self.solver.incumbent_solution
                    self.termination_sent = True
                    for r in range(1, self.size):
                        self.comm.send(None, dest=r, tag=TAG_STEAL_RESPONSE)
                else:
                    # Distribute nodes round-robin to all ranks
                    nodes = []
                    while not self.queue.is_empty():
                        nodes.append(self.queue.pop())
                        
                    distribution = [[] for _ in range(self.size)]
                    for idx, node in enumerate(nodes):
                        dest_rank = idx % self.size
                        distribution[dest_rank].append(node)
                        
                    # Distribute lists
                    for r in range(1, self.size):
                        self.comm.send(distribution[r], dest=r, tag=TAG_STEAL_RESPONSE)
                        
                    # Populate Rank 0's queue
                    for node in distribution[0]:
                        self.queue.push(node)
                        
                    self.incumbent = self.solver.incumbent
                    self.incumbent_solution = self.solver.incumbent_solution
                    if self.incumbent != float('inf'):
                        self._broadcast_incumbent()
        else:
            # Ranks > 0 wait for their initial nodes from Rank 0
            initial_nodes = self.comm.recv(source=0, tag=TAG_STEAL_RESPONSE)
            if initial_nodes is not None:
                for node in initial_nodes:
                    self.queue.push(node)
                self.idle = (self.queue.size() == 0)
            else:
                self.termination_sent = True

        # Synchronization barrier before starting loop
        self.comm.Barrier()
        
        # Primary Cooperative Search Loop
        nodes_count_local = 0
        
        while not self.termination_sent:
            if time_limit and (time.time() - start_time) > time_limit:
                break
                
            # Listen to MPI message events
            self._check_mpi_messages()
            
            if not self.queue.is_empty():
                self.idle = False
                res = self.solver.solve_step(self.queue)
                if res is not None:
                    nodes_count_local += 1
                
                # Check for incumbent improvement
                if self.solver.incumbent < self.incumbent:
                    self.incumbent = self.solver.incumbent
                    self.incumbent_solution = self.solver.incumbent_solution
                    self.has_incumbent = True
                    self._broadcast_incumbent()
            else:
                # Local queue is empty. Transition to starving.
                self.idle = True
                if not self.request_active:
                    self._initiate_work_stealing()
                    
            # Pass Dijkstra termination ring token
            self._process_termination_token()
            
            # Asynchronous Progress Tracking
            current_time = time.time()
            if self.rank != 0:
                if (nodes_count_local - self.last_stats_send_nodes >= 200) or (current_time - self.last_stats_send_time >= 2.0):
                    local_lb = self.queue.get_min_bound() if not self.queue.is_empty() else float('inf')
                    data = (nodes_count_local, self.queue.size(), local_lb)
                    if self.last_stats_req:
                        self.last_stats_req.wait()
                    self.last_stats_req = self.comm.isend(data, dest=0, tag=TAG_PROGRESS)
                    self.last_stats_send_nodes = nodes_count_local
                    self.last_stats_send_time = current_time
            else:
                if current_time - self.last_print_time >= 5.0:
                    local_lb = self.queue.get_min_bound() if not self.queue.is_empty() else float('inf')
                    self.rank_stats[0] = (nodes_count_local, self.queue.size(), local_lb)
                    
                    global_nodes = sum(stats[0] for stats in self.rank_stats.values())
                    global_q = sum(stats[1] for stats in self.rank_stats.values())
                    
                    active_bounds = [stats[2] for stats in self.rank_stats.values() if stats[1] > 0]
                    global_lb = min(active_bounds) if active_bounds else float('inf')
                    
                    if global_lb > self.incumbent:
                        global_lb = self.incumbent
                        
                    if self.incumbent == float('inf') or global_lb == float('inf'):
                        gap = float('inf')
                    elif self.problem.sense == 'maximize':
                        gap = ((global_lb - self.incumbent) / abs(self.incumbent) * 100 
                               if self.incumbent != 0 else 0)
                    else:
                        gap = ((self.incumbent - global_lb) / abs(global_lb) * 100 
                               if global_lb != 0 else 0)
                               
                    elapsed = current_time - start_time
                    nodes_per_sec = global_nodes / elapsed if elapsed > 0 else 0
                    
                    hrs, remainder = divmod(int(elapsed), 3600)
                    mins, secs = divmod(remainder, 60)
                    time_str = f"{hrs:02d}:{mins:02d}:{secs:02d}"
                    
                    print(
                        f"Nodes: {global_nodes:7d} | "
                        f"LB: {global_lb:10.2f} | "
                        f"UB: {self.incumbent:10.2f} | "
                        f"Gap: {gap:6.2f}% | "
                        f"Q: {global_q:6d} | "
                        f"Time: {time_str} | "
                        f"Speed: {nodes_per_sec:7.1f} nodes/s",
                        flush=True
                    )
                    self.last_print_time = current_time
            
            # Yield CPU execution when starving to reduce network polling congestion
            if self.idle:
                time.sleep(0.001)

        # Barrier to finalize all ranks
        self.comm.Barrier()
        
        # Clean up any lingering non-blocking send requests
        MPI.Request.Waitall([req for req in self.incumbent_requests])
        if self.last_stats_req:
            self.last_stats_req.wait()
        
        # Gather final nodes explored
        total_nodes = self.comm.reduce(nodes_count_local, op=MPI.SUM, root=0)
        
        # Gather best incumbent
        all_incumbents = self.comm.gather((self.incumbent, self.rank), root=0)
        
        best_incumbent = float('inf')
        best_rank = -1
        if self.rank == 0:
            for inc, r in all_incumbents:
                if inc < best_incumbent:
                    best_incumbent = inc
                    best_rank = r
                    
        # Broadcast the winning rank's solution vector to Rank 0
        best_solution = None
        if self.rank == 0:
            if best_rank == 0:
                best_solution = self.incumbent_solution
            elif best_rank != -1:
                # Request best solution from rank that found it
                best_solution = self.comm.recv(source=best_rank, tag=100)
        else:
            if self.rank == best_rank:
                self.comm.send(self.incumbent_solution, dest=0, tag=100)
                
        runtime = time.time() - start_time
        return best_incumbent, best_solution, total_nodes or nodes_count_local, runtime
