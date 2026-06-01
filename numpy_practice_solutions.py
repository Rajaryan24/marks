import numpy as np

print("=" * 80)
print("1. STUDENT MARKS ANALYSIS")
print("=" * 80)

# Create an array of marks for 10 students
marks = np.array([78, 85, 92, 88, 76, 95, 82, 89, 71, 94])
print(f"Marks of 10 students: {marks}")

# Find average, maximum, and minimum marks
average_marks = marks.mean()
max_marks = marks.max()
min_marks = marks.min()

print(f"Average marks: {average_marks:.2f}")
print(f"Maximum marks: {max_marks}")
print(f"Minimum marks: {min_marks}")

# Extract marks of top 3 students (sorted in descending order)
sorted_marks = np.sort(marks)[::-1]
top_3_marks = sorted_marks[:3]
print(f"Top 3 marks: {top_3_marks}")

print("\n" + "=" * 80)
print("2. WEATHER DATA SIMULATION")
print("=" * 80)

# Store daily temperatures for a week in °C
temperatures_celsius = np.array([22, 25, 28, 32, 29, 26, 24])
print(f"Temperatures in Celsius: {temperatures_celsius}")

# Convert to Fahrenheit using vectorized operation: (C × 9/5) + 32
temperatures_fahrenheit = (temperatures_celsius * 9/5) + 32
print(f"Temperatures in Fahrenheit: {temperatures_fahrenheit}")

# Identify days with temperature above 30°C using boolean indexing
hot_days = temperatures_celsius[temperatures_celsius > 30]
hot_days_indices = np.where(temperatures_celsius > 30)[0]
print(f"Days with temperature > 30°C: {hot_days} °C")
print(f"Day indices (0-based): {hot_days_indices}")

print("\n" + "=" * 80)
print("3. IMAGE PIXEL MANIPULATION")
print("=" * 80)

# Create a 5×5 grayscale image with random pixel values (0-255)
np.random.seed(42)  # For reproducibility
image = np.random.randint(0, 256, size=(5, 5))
print(f"Original image (5×5):\n{image}\n")

# Normalize pixel values to range [0, 1]
normalized_image = image / 255.0
print(f"Normalized image:\n{normalized_image}\n")

# Flip the image horizontally using slicing
flipped_image = image[:, ::-1]
print(f"Horizontally flipped image:\n{flipped_image}")

print("\n" + "=" * 80)
print("4. E-COMMERCE SALES DATA")
print("=" * 80)

# Create a 2D array: 12 months × 4 products
monthly_sales = np.array([
    [5000, 3000, 2000, 4000],
    [5500, 3200, 2200, 4100],
    [6000, 3500, 2500, 4300],
    [6200, 3700, 2700, 4500],
    [5800, 3400, 2400, 4200],
    [6500, 3900, 2800, 4700],
    [7000, 4100, 3000, 5000],
    [6800, 4000, 2900, 4900],
    [6300, 3800, 2700, 4600],
    [5900, 3600, 2500, 4400],
    [6100, 3750, 2600, 4550],
    [6900, 4050, 2950, 4950]
])

print(f"Monthly Sales (12 months × 4 products):\n{monthly_sales}\n")

# Find total sales per product (column sum)
total_sales_per_product = np.sum(monthly_sales, axis=0)
print(f"Total sales per product: {total_sales_per_product}")
print(f"  Product 1: {total_sales_per_product[0]}")
print(f"  Product 2: {total_sales_per_product[1]}")
print(f"  Product 3: {total_sales_per_product[2]}")
print(f"  Product 4: {total_sales_per_product[3]}\n")

# Find total sales per month (row sum)
total_sales_per_month = np.sum(monthly_sales, axis=1)
print(f"Total sales per month: {total_sales_per_month}")

print("\n" + "=" * 80)
print("5. SPORTS ANALYTICS")
print("=" * 80)

# Store running speeds of football team players (m/s)
running_speeds = np.array([7.5, 8.2, 7.8, 9.1, 8.0, 7.3, 8.5, 8.8, 7.6, 8.3])
print(f"Running speeds (m/s): {running_speeds}")

# Calculate team's average speed
average_speed = running_speeds.mean()
print(f"Team average speed: {average_speed:.2f} m/s\n")

# Find players faster than average
faster_players = running_speeds[running_speeds > average_speed]
faster_indices = np.where(running_speeds > average_speed)[0]
print(f"Players faster than average: {faster_players} m/s")
print(f"Player indices: {faster_indices}\n")

# Sort speeds in ascending order
sorted_speeds = np.sort(running_speeds)
print(f"Sorted speeds (ascending): {sorted_speeds}")

print("\n" + "=" * 80)
print("6. HOSPITAL PATIENT RECORDS")
print("=" * 80)

# Create arrays for patient weights and heights
weights = np.array([70, 85, 65, 90, 78, 72, 88, 76, 82, 68])  # kg
heights = np.array([1.75, 1.80, 1.65, 1.85, 1.72, 1.70, 1.82, 1.78, 1.80, 1.68])  # meters

print(f"Patient weights (kg): {weights}")
print(f"Patient heights (m): {heights}\n")

# Calculate BMI using vectorized formula: BMI = weight / (height²)
bmi = weights / (heights ** 2)
print(f"BMI values: {bmi}\n")

# Identify patients with BMI > 25 (overweight)
overweight_patients = bmi[bmi > 25]
overweight_indices = np.where(bmi > 25)[0]
print(f"Patients with BMI > 25: {overweight_patients}")
print(f"Patient indices (0-based): {overweight_indices}")
print(f"Number of overweight patients: {len(overweight_patients)}")

print("\n" + "=" * 80)
print("7. MATRIX OPERATIONS IN ENGINEERING")
print("=" * 80)

# Create coefficient matrix A and constant vector B
# Solving system:
# 2x + y - z = 8
# -3x - y + 2z = -11
# -2x + y + 2z = -3

A = np.array([
    [2, 1, -1],
    [-3, -1, 2],
    [-2, 1, 2]
], dtype=float)

B = np.array([8, -11, -3], dtype=float)

print(f"Coefficient matrix A:\n{A}\n")
print(f"Constant vector B: {B}\n")

# Solve for X using np.linalg.solve(A, B)
X = np.linalg.solve(A, B)
print(f"Solution X: {X}")
print(f"  x = {X[0]:.4f}")
print(f"  y = {X[1]:.4f}")
print(f"  z = {X[2]:.4f}\n")

# Verify solution by multiplying A @ X (should equal B)
verification = A @ X
print(f"Verification (A @ X): {verification}")
print(f"Original B:          {B}")
print(f"Match: {np.allclose(verification, B)}")

print("\n" + "=" * 80)
print("All 7 scenarios completed successfully!")
print("=" * 80)
