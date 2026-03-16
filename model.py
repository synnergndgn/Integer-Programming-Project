from docplex.mp.model import Model


DEPOT = 0
CUSTOMERS = [1, 2, 3, 4, 5]
N = [DEPOT] + CUSTOMERS


TC = [1, 2]      
UC = [3]         
FC = [4, 5]      


T = [1, 2]      
D = [1]          


truck_cost = {(i, j): 10 for i in N for j in N if i != j}

truck_emission = {(i, j): 2 for i in N for j in N if i != j}

drone_cost = {i: 5 for i in CUSTOMERS}

service_time = {i: 1 for i in CUSTOMERS}
drone_endurance = 5

alpha = 0.5

mdl = Model("Truck_Drone_Delivery_IBM")

x = mdl.binary_var_dict(
    ((t, i, j) for t in T for i in N for j in N if i != j),
    name="x"
)

y = mdl.binary_var_dict(
    ((t, i) for t in T for i in CUSTOMERS),
    name="y"
)

mdl.minimize(
    mdl.sum(
        (truck_cost[i, j] + alpha * truck_emission[i, j]) * x[t, i, j]
        for t in T for (i, j) in truck_cost
    )
    +
    mdl.sum(
        drone_cost[i] * y[t, i]
        for t in T for i in CUSTOMERS
    )
)

for i in CUSTOMERS:
    mdl.add_constraint(
        mdl.sum(x[t, i, j] for t in T for j in N if j != i)
        +
        mdl.sum(y[t, i] for t in T)
        == 1,
        ctname=f"serve_once_{i}"
    )
 
for i in TC:
    mdl.add_constraint(
        mdl.sum(y[t, i] for t in T) == 0,
        ctname=f"truck_only_{i}"
    )

for i in UC:
    mdl.add_constraint(
        mdl.sum(x[t, i, j] for t in T for j in N if j != i) == 0,
        ctname=f"drone_only_{i}"
    )

for t in T:
    mdl.add_constraint(
        mdl.sum(service_time[i] * y[t, i] for i in CUSTOMERS)
        <= drone_endurance,
        ctname=f"drone_endurance_{t}"
    )

for t in T:
    for i in N:
        mdl.add_constraint(
            mdl.sum(x[t, i, j] for j in N if j != i)
            ==
            mdl.sum(x[t, j, i] for j in N if j != i),
            ctname=f"flow_{t}_{i}"
        )

for t in T:
    mdl.add_constraint(
        mdl.sum(x[t, DEPOT, j] for j in CUSTOMERS) == 1,
        ctname=f"start_{t}"
    )
    mdl.add_constraint(
        mdl.sum(x[t, i, DEPOT] for i in CUSTOMERS) == 1,
        ctname=f"end_{t}"
    )

for t in T:
    mdl.add_constraint(
        mdl.sum(y[t, i] for i in CUSTOMERS)
        <=
        len(CUSTOMERS) * mdl.sum(x[t, DEPOT, j] for j in CUSTOMERS),
        ctname=f"drone_activation_{t}"
    )


solution = mdl.solve(log_output=True)

if solution:
    print("\n✅ Optimal Solution Found\n")

    print("🚚 Truck Routes:")
    for (t, i, j), var in x.items():
        if var.solution_value > 0.5:
            print(f" Truck {t}: {i} -> {j}")

    print("\n🚁 Drone Deliveries:")
    for (t, i), var in y.items():
        if var.solution_value > 0.5:
            print(f" Truck {t} drone delivers to customer {i}")

    print(f"\n💰 Total Objective Value: {solution.objective_value}")
else:
    print("❌ No feasible solution found")
