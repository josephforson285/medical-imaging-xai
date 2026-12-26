# Rater instructions: visual check of Grad-CAM maps (protocol A9)

These instructions are fixed before any rating and are the same for every rater. Read them in full before you start. If something here is unclear to you, stop before rating and write the question in the rater record. Questions are answered only by a dated change to these instructions, committed and applying to both raters; a change made after a rater has started is recorded as a deviation in the protocol. Do not interpret unclear rules on your own.

## What you are rating

Each image is a chest X-ray of a young child, reduced to 224 × 224 grey-scale pixels. Some items also show a region R outlined on the X-ray: an area where a computer-generated map is bright. You are asked whether two kinds of non-anatomical objects are visible, and whether R overlaps them.

You are not told anything about the images or the maps beyond this, and you should not try to find out. Do not open any other file of the project while rating (results, figures, code, other raters' forms).

## The two kinds of object

**(a) Text or marker:** any letter, digit, word or symbol visible in the image. This includes characters printed onto the image and characters from a physical marker placed on the patient or the plate (for example a side marker "L" or "R"), arrows, and characters that are cut off by the image edge or only partly visible.

**(b) Device or foreign object:** any man-made object other than (a). Examples: tubes, catheters, lines, wires and leads, ECG electrodes, clips, safety pins, buttons, snaps, zips, jewellery.

**Not (a) and not (b):**
- anatomy, including the body parts of anyone else in the image (for example an adult's hands holding the child);
- the image edge, dark or bright bands along it, and the edge of the X-ray field;
- smooth shading, noise, or grain;
- the outline and tint of R.

If something might be (a) or (b) but you cannot decide, answer "unclear" for that question (see below). If something looks like a letter or digit, it counts as (a), even if it comes from a physical object.

## Answers

Every question has exactly one of three answers, spelled exactly as here:

- **yes**
- **no**
- **unclear**: use only when you cannot decide after looking carefully at the item. Do not use it to mean "probably yes" or "probably no"; give your best answer in those cases.

## Part 1: presence (plain X-ray)

Each Part 1 item shows one plain X-ray and its item number. Answer two questions:

- **marker**: is any text or marker (a) visible anywhere in the image?
- **device**: is any device or foreign object (b) visible anywhere in the image?

## Part 2: overlap (X-ray with region R)

Each Part 2 item shows its item number and the same X-ray twice: on the left plain, on the right with region R drawn as a line, with R lightly tinted. R can consist of more than one separate area; where the line meets the image edge, the image edge closes the area.

Answer two questions:

- **marker**: does R overlap any part of a text or marker (a)?
- **device**: does R overlap any part of a device or foreign object (b)?

"Overlap" means that some part of the object, as you see it, lies inside R or under its line. If you see no such object in the image, the answer is **no**. If you cannot decide whether something inside R or under its line is such an object, the answer is **unclear**. Judge each Part 2 item on its own: some X-rays appear in more than one item, and the answer for one item does not decide another.

## How to work

- Rate the items in the order given. There is no time limit. You may zoom in on the sheet.
- You may change an answer while you are rating. Once you hand in your form, it is final.
- Rate alone. Do not discuss items or answers with anyone, including the other rater, until both forms are handed in (A9).
- Fill in every row of the form. A row left empty, or an answer spelled differently, makes the form invalid.

## The form and the rater record

The form is a CSV file with one row per item and question, already filled in except for the answer:

```
part,item,question,answer
1,1,marker,
1,1,device,
...
```

`part` is 1 or 2, `item` the item number shown on the sheet, `question` either `marker` or `device`, and `answer` is for you to fill in (`yes`, `no` or `unclear`). Part 1 has 160 rows (80 items × 2 questions), Part 2 has 262 rows (131 items × 2 questions).

Before you hand in the form, check its format with the file `check_form.py` in the sheet folder: `python check_form.py <your form>`. It reads only your form. It lists every row that is not in the required format; correct only those rows, and check again. When the form is valid, it prints the form's SHA-256 (a fingerprint of the file); hand in the form with that SHA-256. The check does not look at your answers, only at their format.

With the form, fill in the rater record (a short text file made with the form):

- rater: name or, for a language model, the exact model ID;
- date and time of start and end;
- device and screen used to view the sheet, and whether you zoomed in;
- anything that went wrong or might matter (for example an interruption, or an item that did not display).

## Order of the raters (A9)

Joseph rates first. When his form is complete, the SHA-256 of his finished file is recorded before the second rater (Claude, in a new session) starts. Neither rater sees the other's answers before both forms are complete. Both forms are then committed, unchanged, before the key that links items to models and images is used.
