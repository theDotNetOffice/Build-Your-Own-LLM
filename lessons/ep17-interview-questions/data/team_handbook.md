# Team handbook (made up for this lesson)

This handbook belongs to an imaginary .NET team. Every name, port and rule in it is invented for the
course, so no model has seen it in training.

## Staging environment
The staging API runs on port 7443 behind the internal gateway. Deploy to staging from the main branch
only, after the search and payment tests pass. Staging data is reset every Sunday night.

## Production releases
Production releases happen on Tuesdays and Thursdays before 3 PM. Every release needs one reviewer from
another squad. Roll back first and investigate later if the error rate doubles.

## On-call
The on-call engineer changes every Monday at 10 AM. Pages for the payment service go to the on-call
engineer first and to the payment squad lead after 15 minutes without an answer.

## Code reviews
Pull requests stay under 400 changed lines. Reviewers answer within one working day. Use the
"needs-design" label when a change affects more than one service.

## Leave and holidays
Book leave at least two weeks ahead in the team calendar. Only two people from the same squad may be on
leave in the same week.

## Logging
Never log customer emails, card numbers or passwords. Use the correlation ID header on every request
between services. Logs are kept for 30 days.
