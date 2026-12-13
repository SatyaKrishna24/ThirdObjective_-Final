import numpy as np
import random
import matplotlib.pyplot as plt

# -----------------------------
# Reproducibility
# -----------------------------
np.random.seed(42)
random.seed(42)

# -----------------------------
# System Configuration
# -----------------------------
NUM_TASKS = 30
NUM_VMS = 6
POP_SIZE = 20
ITERATIONS = 40

tasks = np.random.randint(100, 1000, NUM_TASKS)
task_deadline = np.random.randint(20, 50, NUM_TASKS)
task_priority = np.random.randint(1, 5, NUM_TASKS)

vm_capacity = np.random.randint(50, 200, NUM_VMS)
vm_cost = np.random.uniform(0.5, 2.0, NUM_VMS)
vm_energy = np.random.uniform(1.0, 3.0, NUM_VMS)

# -----------------------------
# Metrics
# -----------------------------
def calculate_metrics(solution):
    vm_load = np.zeros(NUM_VMS)
    vm_task_count = np.zeros(NUM_VMS)

    deadline_violation = 0
    total_energy = 0

    for i in range(NUM_TASKS):
        vm = solution[i]
        exec_time = tasks[i] / vm_capacity[vm]

        vm_load[vm] += exec_time
        vm_task_count[vm] += 1

        if exec_time > task_deadline[i]:
            deadline_violation += (exec_time - task_deadline[i])

        total_energy += exec_time * vm_energy[vm]

    makespan = np.max(vm_load)
    load_balance = np.std(vm_load)
    utilization = np.sum(vm_load) / (NUM_VMS * makespan)
    total_exec_time = np.sum(vm_load)
    total_cost = np.sum(vm_load * vm_cost)
    task_balance = np.std(vm_task_count)

    return (makespan, load_balance, utilization,
            total_exec_time, total_cost,
            total_energy, deadline_violation,
            task_balance, vm_task_count, vm_load)

# -----------------------------
# Balanced Fitness
# -----------------------------
def fitness(solution):
    m, lb, util, exec_time, cost, energy, dv, tb, _, _ = calculate_metrics(solution)

    return (
        0.20 * (m / 100) +
        0.15 * (lb / 50) +
        0.15 * (cost / 100) +
        0.15 * (energy / 200) +
        0.15 * (exec_time / 150) +
        0.10 * (dv / 50) +
        0.10 * (tb / 5) -
        0.10 * util
    )

# -----------------------------
# Initialization
# -----------------------------
def init_population():
    population = []
    sorted_tasks = np.argsort(-task_priority)

    for _ in range(POP_SIZE):
        sol = np.zeros(NUM_TASKS, dtype=int)
        for t in sorted_tasks:
            sol[t] = random.randint(0, NUM_VMS - 1)
        population.append(sol)

    return population

# -----------------------------
# DRTWO Update
# -----------------------------
def drtwo_update(sol, best, iteration):
    new_sol = sol.copy()
    prob = 0.9 - (iteration / ITERATIONS)

    for i in range(NUM_TASKS):
        if random.random() < prob:
            new_sol[i] = best[i]
        else:
            new_sol[i] = random.randint(0, NUM_VMS - 1)

    return new_sol

# -----------------------------
# Deadline Fix
# -----------------------------
def temporal_adjustment(sol):
    new_sol = sol.copy()

    for i in range(NUM_TASKS):
        vm = sol[i]
        exec_time = tasks[i] / vm_capacity[vm]

        if exec_time > task_deadline[i]:
            new_sol[i] = np.argmax(vm_capacity)

    return new_sol

# -----------------------------
# Mutation (strong)
# -----------------------------
def mutation(sol):
    new_sol = sol.copy()

    for i in range(NUM_TASKS):
        if random.random() < 0.2:
            new_sol[i] = random.randint(0, NUM_VMS - 1)

    return new_sol

# -----------------------------
# Main Algorithm
# -----------------------------
def DRTWO():
    population = init_population()
    best = min(population, key=fitness)

    makespan_hist, exec_hist, lb_hist = [], [], []
    cost_hist, energy_hist = [], []

    stagnation = 0
    prev_best = float('inf')

    for it in range(ITERATIONS):
        new_population = []

        for sol in population:
            s1 = drtwo_update(sol, best, it)
            s2 = temporal_adjustment(s1)
            s3 = mutation(s2)

            if fitness(s3) < fitness(sol):
                new_population.append(s3)
            else:
                new_population.append(sol)

        population = new_population
        population[0] = best
        best = min(population, key=fitness)

        m, lb, u, ex, cost, energy, dv, tb, vm_tasks, vm_load = calculate_metrics(best)

        makespan_hist.append(m)
        exec_hist.append(ex)
        lb_hist.append(lb)
        cost_hist.append(cost)
        energy_hist.append(energy)

        print(f"Iter {it+1}: Makespan={m:.2f}, Exec={ex:.2f}, LB={lb:.2f}, Cost={cost:.2f}, Energy={energy:.2f}")

        # Stagnation fix
        if m == prev_best:
            stagnation += 1
        else:
            stagnation = 0

        prev_best = m

        if stagnation >= 5:
            print("⚡ Restarting population...")
            for i in range(POP_SIZE // 2):
                population[i] = np.random.randint(0, NUM_VMS, NUM_TASKS)
            stagnation = 0

    return best, makespan_hist, exec_hist, lb_hist, cost_hist, energy_hist

# -----------------------------
# Run
# -----------------------------
best_solution, makespan_hist, exec_hist, lb_hist, cost_hist, energy_hist = DRTWO()

print("\nBest Task -> VM Mapping:")
print(best_solution)

# -----------------------------
# 🔥 VM-wise Allocation (FIXED OUTPUT)
# -----------------------------
print("\nVM-wise Task Allocation:")

vm_allocation = {i: [] for i in range(NUM_VMS)}

for task_id, vm in enumerate(best_solution):
    vm_allocation[vm].append(task_id)

for vm in range(NUM_VMS):
    print(f"VM {vm}: Tasks -> {vm_allocation[vm]} | Count = {len(vm_allocation[vm])}")

# -----------------------------
# Graphs
# -----------------------------
plt.figure()
plt.plot(makespan_hist)
plt.title("Makespan")
plt.ylabel("Makespan(secs)");plt.xlabel('Iterations')
plt.grid()
plt.show()

plt.figure()
plt.plot(exec_hist)
plt.title("Execution Time")
plt.ylabel("Execution Time(secs)");plt.xlabel('Iterations')
plt.grid()
plt.show()

plt.figure()
plt.plot(lb_hist)
plt.title("Load Balance")
plt.ylabel("Load Balance(secs)");plt.xlabel('Iterations')
plt.grid()
plt.show()

plt.figure()
plt.plot(cost_hist)
plt.title("Cost")
plt.ylabel("Cost($)");plt.xlabel('Iterations');
plt.grid()
plt.show()

plt.figure()
plt.plot(energy_hist)
plt.title("Energy")
plt.ylabel("Energy");plt.xlabel('Iterations');
plt.grid()
plt.show()
import matplotlib.pyplot as plt

# Methods and updated values
methods = ['MFSO', 'SFO', 'PSO','ASQNO','DRTWO(Proposed)']
load_balance = [3, 5, 8,2.82,2.90]         # Lower is better
cost = [0.27, 0.32, 0.41,0.18,0.15]        # Lower is better
execution_time = [27, 30, 35,26.75,104.69]    # Lower is better

# Function to plot bar charts
def plot_bar_chart(values, title, ylabel, color):
    plt.figure(figsize=(8, 5))
    plt.bar(methods, values, color=color)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel('Methods')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for i, val in enumerate(values):
        offset = 1 if max(values) > 10 else 0.02
        plt.text(i, val + offset, str(val), ha='center', va='bottom')
    plt.tight_layout()
    plt.show()

# Plotting individual charts
plot_bar_chart(load_balance, 'Load Balance Comparison', 'Load Balance (Seconds)', 'skyblue')
plot_bar_chart(cost, 'Cost Comparison', 'Cost ($)', 'lightcoral')
plot_bar_chart(execution_time, 'Execution Time Comparison', 'Execution Time (Seconds)', 'lightgreen')

