import maths

# Create an instance of the Maths class
math_instance = maths.Maths(20, 5, 3)

# Call the methods
print(math_instance.add())        # Output: 18
print(math_instance.subtract())   # Output: 2
print(math_instance.multi())      # Output: 150

import person

# Create an instance of the Person class
person_instance = person.Person("Alice", 30)
# Call the greet method
print(person_instance.greet())  # Output: Hello, my name is Alice and I am 30 years old.

from person import Student
# Create an instance of the Student class
student_instance = Student("Bob", 20, "S12345")
# Call the greet method
print(student_instance.greet())  # Output: Hello, my name is Bob, I am 20 years old, and my student ID is S12345.

import PYTHON