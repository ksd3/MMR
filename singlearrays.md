# Traversing through 1D arrays

arrays are: [1,2,3]
for i in array:
    print(i)
for index, element in enumerate(array):
    print(index, element)
because enumerate uses an iterator (i.e. goes through one element at a time) this can be exploited for monotonicity
usually we want c-style traversal of an array
for i in range(len(array)):
    print(array(i))
range() is (start, stop-1, step)
so range(1,10,2) is 1 3 5 7 9
two-pointer traversal: these kinds of problems are usually based on going through an array once with two pointers
i=0,j=0;while i<len(array):
    print(array(i))
    i=i+1
    j=j+1
j can be made to move faster than i
i=0, j=0; while i<len(array) and j<len(array):
    print(array(i))
    i=i+1
    print(array(j))
    j=j+2
j can also be made to iterate backwards through the array:
i=0,j=len(array); while i<len(array) and j>-1:
    print(array(j))
    j=j-1
    print(array(i))
    i=i+1
however to make it more pythonic, we can set an iterator to the end of the list
for left, right in zip(array, reversed(array)):
    print(array(left))
    print(array(right))
now zip() lets you simultaneously iterate through multiple arrays. when unequal, zip() stops at the smallest length
array=[1,2]
array2=[22,32,42,52]
for left, right in zip(array, array2):
    print(array[left])
    print(array2[right])
% the output is 1 22 2 32
but zip returns tuples so for left in zip(array,array2): print ((left[0], left[1])) works. distinguish between accessing elements directly and accessing indices
the best tactic is for index, (element1, element2) in zip(array1, array2)

this is the basis of the two-pointer technique: traverse a single array with two pointers. some common techniques are: travel with one pointer fast, with another pointer slow
i,j,=0,0
while j<len(array):
    if condition(array[j]):
        i=j
        print(array[i])
        i=i+1

    j=j+1
and the expectation is that the condition will not be met as often as you iterate through the array.

you can do reverse iteration of an array:
array = [1, 2, 3, 4, 5]

for i in range(len(array) - 1, -1, -1):
    print(array[i])

because in python -1 is set to the end of an array. in general array[-k] means the k'th element from the end of the array. so k must be from 1 to len(array) k[-0] is k[0] so that won't work. 

now two pointers also maintain a sliding window of some sort
i=0,j=5
while j<=len(array):
    print(array[i:j])
    i=i+1
    j=j+1

maintains a sliding window of length 5

prefix sums:
sometimes you want to have an array that stores the sum until now property:
array=[1,2,3,4,5]
newarray=[]
sum=0
for value in array:
    sum=sum+value
    newarray.append(sum)
print(newarray)

or you can do products as well

for value in array:
    sum=sum*value
    newarray.append(value)

(you can also overwrite the value so far)
two important properties fall out of this. the first is that the element-so-far is a representation that encodes all information that was there in the array so far. 
prefix sum of [1,2,3,41,51,61,71] until 3 is
[1,3,6,41,51,61,71]
and your pointer is at 6. so that is effectively equivalent to processing [6,41,51,61,71] where 6 is the encoded representation. 
now, the sum of the continuous subarray in [1,2,3,4,5] can be calculated using the prefix sum: [1,3,6,10,15] -> that is, the sum of [2,3] can be calculated using prefixsumarray[2]-prefixsumarray[0]. that is, the sum of elements from leftindex to rightindex is the difference of the prefix array[rightindex]-prefixarray[leftindex-1]

searching arrays
in general you cannot do better than linear search in the worst case: for i in array: if i==itemyouweresearchingfor: print(i, sometimes index)
if the array is monotonic (i.e. sorted in some way or the other), you can do binary search:
def binarysearch(array, elementtosearch):
    start=0
    end=len(array)-1
    while start<=end:
        mid=(start+end)//2
        if array[mid]>elementtosearch:
            end=mid-1
        elif:
            start=mid+1
        else:
            return mid
    return -1

this is the optimal implementation. the trick is always always figuring out which part of the array you are going to searhc on, and only then doing the search (in this case, returning mid)

inserting in an array:

sorting arrays:
optimally sorting arrays is O(nlogn) without knowing more information about the array.

but there are multiple approaches and each of them has pros and cons

1. exchange sort: the simplest algorithm. the idea is that you iterate through every possible pair of elements in the array and swap them repeatedly.
for i in range(len(array)):
    for j in range(1,len(array)):
        if array[i]>array[j]
            array[i],array[j]=array[j],array[i] (i.e. a swap operation)

2. bubble sort: the idea is that you swap elements that are out of order and the largest element 'bubbles' up to a point in the array
for i in range(len(array)):
    for j in range(len(array)-1-i): # this is done because every pass puts the largest element in the right place
        if array[i]>array[j+1]:
            array[i],array[j+1]=array[j+1],array[i]

3. insertion sort: the idea is that you have one pointer going through the array slowly, and the second pointer goes through it, and inserts each element into its correct position
for i in range(1,len(array)):
    key=array[i]
    j=i-1
    while j>=0 and array[j]>key:
        array[j+1]=array[j]
        j=j-1
    array[j+1]=key
note that that involves a copying operation i.e. each element is copied twice

4. selection sort: the idea is that you repeatedly find the smallest element in the unsorted portion and swap it with the first element of that portion
for i in range(len(array)):
    minimum_index=i
    for j in range(i+1, len(array)):
        if array[j]<array[minimum_index]:
            minimum_index=j
    array[i], array[minimum_index]=array[minimum_index],array[j]

5. merge sort: the first of the big merge algorithms. the idea is that you define an algorithm called merge that merges two sorted arrays
def merge(array1, array2):
    i=0
    j=0
    newarray=[]
    while i<len(array1) and j<len(array2):
        if array1[i]<array2[j]:
            newarray.append(array1[i])
            i=i+1
        else
            newarray.append(array2[j])
            j=j+1
    newarray.extend(array1[i:])
    newarray.extend(array2[j:])
    return newarray


and then you recursively merge parts of the unsorted array:
def mergesort(array):
    if len(array)<=1:
        return array
    else:
        mid=len(array)//2
        return merge(mergesort(array[:mid]), mergesort(array[mid:])

6. quicksort: the idea is that you define an operation called partition that says this: let me pick a single point in the array. then, all elements to the left of that point are necessarily smaller, and right are greater. no exceptions
but there are many arguments over how to choose the pivot. how _do_ you choose it? there are two main schemes, lomuto and hoare partitioning. both rely on the piacking the pivot such that the pivot is necessarily. quicksort is a family of algorithms where people argue over pivot selection and processing. let's look at the simplest example of partitioning. let's say all elements are unique for simplicity

def partition(myarray):
    # pick random pivot
    pivot_index = int(len(myarray) * __import__('random').random()) # pick a random index
    pivot_element=myarray[pivot_index]
    lesserarray=[]
    greaterarray=[]
    for index, _ in enumerate(myarray):
        if index!=pivot_index:
            if myarray[index]<pivot_element:
                lesserarray.append(myarray[index])
            else:
                greaterarray.append(myarray[index])
    return lesserarray, greaterarray, pivot_element

% so given [3,2,1,5,4,6,7,8] and the pivot element is 4, you get:
lesserarray=[3,2,1]
greaterarray=[5,6,7,8]
now, partiallysortedarray=(lesserarray.append(pivot_element)).extend(greaterarray)
% this guarantees that pivot_element is at the right position.
so that is quicksort: recursively apply this to left and right arrays
def quicksort(myarray):
    if len(myarray)<=1:
        return myarray
    else:
        lesserarray, greaterarray, pivot_element=partition(myarray)
        return quicksort(lesserarray)+[pivot_element]+quicksort(greaterarray)

this is completely correct and does work! now, there are of course inefficiences, but this is the right implementation. how can we improve this?

the main idea is that we can process the array if we take the pivot out of the way and swap it back in when needed. so what we are saying is, let's choose a pivot randomly, and then swap it with the element at the back of the array. so for example, [3,7,1,5,4,6,2,8] -> let's say 4 is the pivot, then get [3,7,1,5,8,6,2,4]. now ignore 4. let's see where we need to place the 4. if we iterate through the array, then we want to return the _place_ where 4 should be inserted such that all elements to the left of 4 are less than it, and all elements greater than 4 are to the right of it. but since our array is not necessarily partially sorted, we need to also send elements that are greater than 4 to the right somewhere, when starting form the left, and vice versa. so let's use our two-pointer approach. let's put one pointer at i=0, and one at j=len(array)-2 (remember, ignore the last element). then it's simply:
while array[i]<pivot_value:
    i=i+1
while array[j]>pivot_value:
    j=j-1
% at this point we reach a stage where array[i] and array[j] greater or less than 4 respectively, so swap them
array[i],array[j]=array[j],array[i]
and to prevent infinite swapping, i=i+1; j=j+1
so in practice, [3,7,1,5,8,6,2,4] will swap 7 and 2. [3,2,1,5,8,6,7,4]. then it will continue. when i=3,j=4, we need to stop. at this point we have covered the entire array. so this is only possible when i<=j is the condition. so as soon as i becomes equal to j, remember, i is being incremeted before j, stop. then swap the pivot at array[len(array)-1] with array[i-1]. so [3,2,1,5,8,6,7,4] goes to [3,2,1,4,8,6,7,5]. now we are guaranteed that 4 is at the right position. okay. now recursively partition each individual subarray to the LEFT of the pivot, so myarray[:i] and myarray[i+1:]. this will get you the sorted array. but wait! another optimization, why would we select a random index as our pivot at all, just start at the last element as the pivot anyway! so let's put together this function called partition2 

def partition2(myarray):
    pivot_index=len(myarray)-1
    pivot_element=myarray[pivot_index]
    i=0, j=len(myarray)-2
    while i<=j:
        while myarray[i]<pivot_value: i=i+1
        while myarray[j]>pivot_value: j=j-1
        myarray[i],myarray[j]=myarray[j],myarray[i]
    myarray[i-1],myarray[pivot_index]=myarray[pivot_index],myarray[i-1]
    return myarray, i-1

def quicksort2(myarray):
    if len(myarray)<=1:
        return myarray
    else:
        myarray, pivot_index=partition2(myarray)
        return quicksort(myarray[:pivot_index])+quicksort(myarray[pivot_index+1:])

and this is another valid implementation of quicksort! this is called hoare-style partitioning.

but let's think about it another way. 
