import planner
planner.Planner_Init(2)
r = planner.Planner_GeneratePaths([840,600],
    [[100,300,0],[740,300,0]],
    [[400,300,0],[100,300,0]])
print("result:", r)
for p in planner.Planner_GetPaths(): print(len(p), p[-1])