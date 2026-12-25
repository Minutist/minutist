//! Gated real-model comparison of flat and heading-aware Markdown chunking.
//!
//! Indexes the same invented work documents once per chunking arm and runs the
//! same paraphrased queries through the dense + lexical + RRF fusion used by the
//! chat-window retrieval path. The documents reuse section names across products
//! and sites, so a chunk that has lost its heading is ambiguous.
//!
//! `#[ignore]`d like `retrieval_quality_eval.rs`. Run it with the model path set:
//!
//!   MINUTIST_BGE_M3_PATH=/path/to/bge-m3-Q8_0.gguf \
//!   cargo test -p embedder --test structure_retrieval_eval -- --ignored --nocapture

use std::ops::Range;
use std::path::PathBuf;

use embedder::Bgem3Embedder;
use minutist_common::Embedder;
use persistence::{NewChunk, RagStore, RetrievedChunk};
use rag_retrieval::Chunk;

/// The values `ipc-bridge` chunks attachments with.
const CHUNK_CHARS: usize = 1024;
const CHUNK_OVERLAP: usize = 200;

const K: usize = 3;

/// The model GGUF, or `None` (→ skip) when the gating var is unset/empty.
fn model_path() -> Option<PathBuf> {
    std::env::var("MINUTIST_BGE_M3_PATH")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

const PLATFORM: &str = r#"# Harbourline Platform Operations Handbook

This handbook is maintained by the platform group for the three shared services that the product teams build on: the Kestrel Gateway, the Marlin Queue and the Osprey Archive. Each service chapter follows the same outline so that an engineer on call can find the same kind of information in the same place. Where a chapter is silent on a topic, the general engineering standards apply. Changes to this handbook are proposed as pull requests against the operations repository and need one approval from the owning squad and one from the on-call lead.

## Kestrel Gateway

### Overview

The gateway terminates public traffic for every customer-facing application. It checks credentials, applies per-tenant policy, and forwards requests to internal services over mutual TLS. It holds no customer data of its own; the only state it keeps is a short-lived cache of credential lookups and the counters it uses to enforce policy. The gateway squad, led by Ingrid Solheim, owns the service and its configuration repository.

### Limits

Each tenant may send 600 requests per minute before the gateway begins to reject traffic with a retry hint. Bursts of up to twice that rate are tolerated for ten seconds. Request bodies larger than 8 MB are refused outright, and clients that need to move bigger files are expected to use the signed upload flow instead. A tenant that needs a higher ceiling must ask through the account team, who will check capacity with the squad before agreeing.

### Rollout

New gateway releases go first to the internal tenant for a full working day. They then move to five percent of public traffic, where they sit for two hours while the squad watches the error rate and tail latency. If both stay within the normal band, the release continues to everyone. Releases are not started after 2 pm on a Friday. Rolling back means repointing the load balancer at the previous fleet, which is kept running until the following morning.

### Retention

Access logs are kept for 45 days in the hot store and then deleted. They record the route, status, latency and tenant identifier but never the request body or any header that carries a credential. Security may place a hold on a specific tenant's logs during an investigation, in which case the deletion job skips them until the hold is lifted in writing.

### Support

Pages for the gateway reach the primary on-call engineer immediately and escalate to the squad lead after fifteen minutes without acknowledgement. Customer-reported faults that do not trip an alarm are triaged by the next business morning.

## Marlin Queue

### Overview

The queue carries work between services that do not need an immediate answer, such as sending receipts, rebuilding search indexes and producing nightly statements. Producers publish messages to named topics; consumers pull them in order within a partition. Delivery is at least once, so every consumer must be able to see the same message twice without doing harm. The data squad under Ravi Menon looks after the brokers and the client libraries.

### Limits

A single message may be no larger than 256 KB. Producers that have more to say should write the payload to object storage and publish a reference to it. Each topic can have at most 48 partitions, and a consumer group that falls more than two million messages behind raises an alarm, because catching up from further back than that tends to starve the other groups on the same broker.

### Rollout

Broker upgrades are performed one node at a time, and the next node is not touched until every partition has its full set of replicas again. The squad books a four-hour window on a Sunday morning and posts a notice to the engineering channel on the preceding Wednesday. Client library changes follow the usual release train and must remain compatible with the two previous broker versions.

### Retention

Messages stay on the broker for seven days whether or not they have been consumed. Topics that feed financial reporting are the exception and are mirrored to cold storage, where they remain for seven years. Nobody should treat the queue as a system of record; if a fact matters after a week, the consumer must write it somewhere durable.

### Support

The data squad runs a business-hours rota for questions and an after-hours page for broker health only. A stuck consumer is the owning product team's problem unless the broker itself is at fault.

## Osprey Archive

### Overview

The archive is the long-term home for signed contracts, invoices, inspection photographs and other files that must be produced years later. Files are written once and never modified; a new version is a new object with a pointer to its predecessor. Ownership sits with the records squad, whose lead is Helen Adebayo.

### Limits

Uploads are capped at 5 GB per object. A tenant may store up to 20 TB before the squad requires a capacity review. Restores from the deepest storage tier are not instant and should be expected to take as long as twelve hours, so product screens must tell the user that the file is on its way rather than showing a spinner.

### Rollout

Archive changes are deployed behind a flag and exercised against a shadow copy of one month of traffic before the flag is turned on. Because a mistake here can be permanent, any change to the deletion path needs sign-off from both the records lead and the privacy officer. There is no percentage-based release for this service.

### Retention

Contracts are held for ten years after they expire. Inspection photographs are held for six years. When a customer closes their account, their files are exported to them and then destroyed 90 days later, unless a legal hold applies.

### Support

Restore requests are raised as tickets and handled within one business day. There is no out-of-hours paging for the archive except for suspected data loss.

## Service contact and capacity register

The table below is the register used during incident calls. It is reviewed on the first Monday of each quarter by the on-call lead, who confirms every row with the named owner.

| Component | Owner | Pager group | Peak capacity | Recovery target | Standby location | Last drill |
|---|---|---|---|---|---|---|
| Kestrel edge proxy | Ingrid Solheim | gateway-primary | 12,000 requests per second | 5 minutes | Geelong | 3 February |
| Kestrel policy engine | Tomas Berg | gateway-primary | 9,500 decisions per second | 15 minutes | Geelong | 17 March |
| Kestrel credential cache | Amara Okonkwo | gateway-secondary | 2 million entries | 10 minutes | Ballarat | 9 January |
| Marlin brokers | Ravi Menon | data-primary | 85,000 messages per second | 30 minutes | Ballarat | 22 April |
| Marlin schema registry | Lena Fischer | data-primary | 400 schema writes per hour | 1 hour | Geelong | 6 May |
| Marlin mirror job | Josh Tanaka | data-secondary | 3 TB per night | 4 hours | Bendigo | 28 February |
| Osprey ingest workers | Helen Adebayo | records-primary | 1,200 uploads per minute | 2 hours | Bendigo | 11 June |
| Osprey metadata index | Carlos Ibarra | records-primary | 900 million objects | 6 hours | Ballarat | 30 May |
| Osprey restore scheduler | Mei Lin Chua | records-secondary | 300 restores per day | 24 hours | Bendigo | 14 April |
| Shared certificate issuer | Priyanka Rao | platform-security | 50,000 certificates | 20 minutes | Geelong | 2 July |
| Shared configuration store | Owen Blackwood | platform-security | 7,000 reads per second | 10 minutes | Ballarat | 19 August |
| Shared metrics pipeline | Fatima Haddad | observability | 4 million series | 45 minutes | Bendigo | 8 September |

## Incidents

Anyone may declare an incident. The first responder names an incident lead, opens a call and starts a written timeline. The lead decides what to do; others advise. Customer communication goes through the support desk, who publish an update at least every half hour while the fault is visible to customers. Within five business days the lead circulates a review that describes what happened, what made it worse, and which actions have an owner and a date. Reviews do not assign blame to individuals.
"#;

const DEVICES: &str = r#"# Calderwood Clinics Field Device Release Plan

This plan covers the firmware releases scheduled for the three bedside and home-care devices that Calderwood Clinics supplies to its partner practices: the Wren patient monitor, the Heron infusion pump and the Finch glucose sensor. It is read by the engineering, clinical safety and field service teams. Dates are targets until the release board confirms them, and no release leaves the board without a signed risk review.

## Wren monitor

### Scope

Release 4.2 for the Wren adds a trend screen covering the previous day of readings, replaces the alarm tones that nurses reported as hard to tell apart, and fixes a fault where the screen stayed dim after being lifted off its cradle. Wireless export of readings to the ward system is deliberately left out and will be considered for the following release.

### Rollout

The monitor update is distributed over the clinic network and installs while the unit sits on its cradle. It begins at the Fernleigh practice with twelve units for two weeks. If the ward staff report no new alarm problems, the remaining sites receive it in weekly groups. A unit that is attached to a patient never installs, however long the update has been waiting.

### Battery

A fully charged Wren is expected to run for nine hours of continuous monitoring. Below fifteen percent the unit sounds a low-priority tone every five minutes. Packs that hold less than seventy percent of their original capacity are swapped during the annual service visit, and the old cells are returned to the supplier for recycling.

### Calibration

The blood pressure module is checked against a reference simulator once a year by a field technician. A unit that drifts by more than three millimetres of mercury is withdrawn and returned to the workshop. Temperature probes are not calibrated in the field; they are replaced.

### Known issues

The trend screen can take several seconds to draw after a unit has been running for more than a week without a restart. Ward staff have been told to restart monitors during the Sunday cleaning round until the fix ships.

## Heron pump

### Scope

Release 2.9 for the Heron introduces a drug library with hard upper bounds for twenty common infusions, adds a confirmation step when a rate is more than doubled, and records the operator badge number against every change. It does not alter the motor control code, which keeps the previous validation evidence applicable.

### Rollout

Pumps cannot be updated over the air. A field technician visits each site, loads the file from an encrypted drive, and runs the self-test before handing the pump back. The first site is the Oakridge day ward, chosen because it has spare pumps to cover the ones being worked on. The whole fleet is expected to be done by the end of August.

### Battery

The Heron runs for six hours at a typical infusion rate. It refuses to start a new programme when less than thirty minutes of charge remains, although an infusion that is already running continues until the pack is flat, with an alarm that cannot be silenced.

### Calibration

Delivery accuracy is verified every six months by running a measured volume into a graduated vessel. The acceptable error is five percent either way. Pumps that fail are quarantined with a red tag and must not be returned to the ward, even as a spare.

### Known issues

Scrolling quickly through the drug library can skip an entry on units with the older keypad. Operators are asked to read the drug name aloud before confirming.

## Finch sensor

### Scope

Release 1.6 for the Finch shortens the warm-up period after a new sensor is applied, adds a predicted-low warning twenty minutes ahead, and allows a second carer to follow readings from their own phone. The measurement algorithm is unchanged.

### Rollout

The phone application carries the new sensor firmware, so the update arrives through the app stores. Release is staged by store: ten percent of users on the first day, half after three days and everyone after a week. Families who use a clinic-supplied handset receive it only after the clinic has tested it, about a fortnight behind the public.

### Battery

Each disposable sensor is rated for fourteen days of wear. The transmitter is sealed and cannot be recharged; it is thrown away with the sensor. The phone application warns the wearer one day before the sensor expires.

### Calibration

Finch sensors are calibrated at the factory and need no finger-prick readings in normal use. A wearer whose symptoms disagree with the displayed value should confirm with a blood test and trust the blood test.

### Known issues

Readings can be falsely low when the wearer lies on the sensor during sleep. The application cannot tell this apart from a true low.

## Verification matrix

Every row must show a pass before the release board meets. Failures are raised as defects and the row is run again from the start after the fix.

| Test case | Device | What is exercised | Environment | Lead tester | Duration | Status |
|---|---|---|---|---|---|---|
| VT-101 | Wren | Alarm tones distinguishable at three metres | Simulated ward with background noise | Nadia Petrov | 2 days | Passed |
| VT-102 | Wren | Screen wakes after removal from cradle | Bench with 40 cradle cycles per hour | Sam Whitlock | 1 day | Passed |
| VT-103 | Wren | Trend screen with a full day of stored readings | Bench with replayed patient data | Nadia Petrov | 3 days | Failed once, rerun |
| VT-114 | Wren | Update deferred while a patient is attached | Bench with patient simulator | Devon Achterberg | 1 day | Passed |
| VT-201 | Heron | Drug library rejects a rate above the hard bound | Pharmacy test rig | Grace Muthoni | 4 days | Passed |
| VT-202 | Heron | Confirmation shown when rate is doubled | Pharmacy test rig | Grace Muthoni | 1 day | Passed |
| VT-207 | Heron | Operator badge recorded after power loss | Bench with forced power cuts | Luis Ferreira | 2 days | In progress |
| VT-209 | Heron | Flat battery alarm cannot be muted | Bench with drained pack | Sam Whitlock | 1 day | Passed |
| VT-301 | Finch | Warm-up completes within forty minutes | Climate chamber at 34 degrees | Aiko Watanabe | 5 days | Passed |
| VT-302 | Finch | Predicted-low warning lead time | Replayed overnight traces | Aiko Watanabe | 6 days | In progress |
| VT-305 | Finch | Follower phone loses signal and recovers | Two handsets on separate carriers | Luis Ferreira | 2 days | Not started |
| VT-310 | Finch | Expiry notice across a time zone change | Handset with clock moved forward | Devon Achterberg | 1 day | Passed |

## Release governance

The release board meets on alternate Thursdays and is chaired by the head of clinical safety, Dr Moira Kettering. It may approve, reject or defer. A deferral must name the missing evidence and who will provide it. Emergency fixes for a hazard that could injure a patient can be approved by the chair and one other member without waiting for the meeting, provided the full board reviews the decision at its next sitting. Field service keeps a register of which serial numbers carry which version, and reconciles it against the clinic inventory at the end of every month.
"#;

const PEOPLE: &str = r#"# Tamarind Foods Finance and People Policy

This policy sets out how Tamarind Foods handles spending, leave and approvals at its three sites: the Brisbane office, the Hobart cannery and the Darwin depot. The sites differ because their awards, suppliers and travel distances differ. Where a site section says nothing, the company rule at the end of this document applies. The finance controller, Beatrix Oyelaran, owns the policy and reviews it every March.

## Brisbane office

### Expenses

Staff based in Brisbane claim through the finance system within thirty days of spending the money. Meals while travelling are reimbursed up to 70 dollars a day on presentation of receipts. Taxis to the airport are covered before 7 am and after 7 pm; at other times staff are expected to take the train. Client entertainment needs the agreement of a department head beforehand, and alcohol is never claimable on a staff-only occasion.

### Leave

Office staff accrue four weeks of annual leave a year. The office closes between Christmas and New Year, and three days of leave are set aside for the closure. Requests of a week or longer should be lodged a month ahead so that cover can be arranged, particularly in the finance team around the end of each quarter.

### Approvals

A manager may approve purchases up to 2,000 dollars. Anything larger goes to the department head, and purchases above 15,000 dollars also need the controller. Splitting an order to stay under a threshold is treated as a breach of this policy.

### Facilities

The office is on the fourth floor of the Meridian building. Visitors sign in at reception and wear a badge. The meeting rooms are booked through the calendar, and a booking that nobody has attended after fifteen minutes is released. Bicycle storage and showers are in the basement.

## Hobart cannery

### Expenses

Cannery staff hand paper claims to the site administrator, who enters them each Friday. The daily meal allowance when travelling off site is 55 dollars, paid as a flat amount without receipts. Protective boots are reimbursed up to 180 dollars once a year. Personal vehicle use between the cannery and the cold store is paid at the published kilometre rate.

### Leave

Production staff on rotating shifts accrue five weeks of annual leave a year. No leave is granted during the stone fruit peak from January to the end of March except in genuine emergencies, and requests for that period are declined automatically. The roster for Easter is published six weeks in advance.

### Approvals

A shift supervisor may approve purchases up to 750 dollars. The plant manager, Callum Reardon, approves anything above that, and capital items over 10,000 dollars go to the quarterly capital committee. Emergency repairs that would otherwise stop a line can be authorised by the duty engineer and ratified the next working day.

### Facilities

The cannery floor requires hairnets, hearing protection and closed footwear at all times. Visitors are escorted. The staff car park floods after heavy rain, and the overflow area behind the boiler house should be used when the yellow sign is out.

## Darwin depot

### Expenses

Depot drivers and warehouse hands claim through the phone application, attaching a photograph of each receipt. Overnight runs attract an allowance of 95 dollars to cover dinner and breakfast. Fuel is bought only with the fleet card; cash fuel purchases are not reimbursed unless the card terminal was out of service and the site lead is told that day.

### Leave

Depot employees receive an extra week on top of the standard four in recognition of the remote location. During the wet season the depot runs a reduced crew, and staff are encouraged to take their leave between December and February. One return airfare to a southern capital is provided every two years.

### Approvals

The depot lead, Winona Carrick, approves purchases up to 5,000 dollars, a higher figure than elsewhere because replacement parts often have to be air freighted at short notice. Larger purchases go to the operations director.

### Facilities

The yard is one way, entering from the Anzac Road gate. Forklifts have right of way. A cool room is set aside for rest breaks whenever the forecast exceeds thirty-five degrees, and outdoor loading stops for ten minutes in every hour on those days.

## Approved supplier register

Orders should go to a supplier on this register wherever one covers the goods. A new supplier is added by the controller after two references and an insurance check.

| Supplier | Goods or service | Site served | Payment terms | Order lead time | Account contact | Contract ends |
|---|---|---|---|---|---|---|
| Bellbird Packaging | Steel cans and lids | Hobart | 45 days from invoice | 6 weeks | Theo Marchetti | 30 June 2027 |
| Southern Label Works | Printed labels and cartons | Hobart | 30 days from invoice | 3 weeks | Ana Ruiz | 31 March 2027 |
| Coldchain Tasman | Refrigerated haulage | Hobart | 14 days from invoice | 2 days | Gordon Pike | 1 November 2026 |
| Derwent Boiler Services | Boiler inspection and repair | Hobart | 30 days from invoice | 1 week | Iris Fontaine | 15 August 2027 |
| Topend Pallet Company | Hardwood and plastic pallets | Darwin | 30 days from invoice | 10 days | Marcus Yunupingu | 28 February 2028 |
| Arafura Forklift Hire | Forklift lease and servicing | Darwin | Monthly in advance | 4 weeks | Kelly Drummond | 9 May 2027 |
| Monsoon Pest Control | Pest inspection and baiting | Darwin | 7 days from invoice | 3 days | Sunil Patel | 30 September 2026 |
| Riverside Office Supply | Stationery and kitchen goods | Brisbane | 30 days from invoice | 2 days | Megan Holt | 31 December 2026 |
| Meridian Print Studio | Brochures and signage | Brisbane | 21 days from invoice | 8 days | Oskar Lindqvist | 30 April 2027 |
| Quillon Software | Payroll and rostering licences | All sites | Annually in advance | 5 weeks | Farah Nasser | 1 July 2028 |
| Wattle Safety Gear | Gloves, boots and hearing protection | All sites | 30 days from invoice | 1 week | Ben Okafor | 31 January 2027 |
| Harbour Travel Desk | Flights and accommodation | All sites | 14 days from invoice | Same day | Lucy Tran | 30 June 2026 |

## Company rules

Conflicts of interest must be declared to the controller in writing before the person takes part in a decision. Gifts worth more than 100 dollars are politely returned or donated. Staff who suspect fraud may raise it with the controller, with any director, or through the anonymous reporting line, and will not be disadvantaged for doing so in good faith. Records that support a payment are kept for seven years. A breach of this policy is handled under the disciplinary procedure, which gives the person a chance to respond before any decision is made.
"#;

/// `(source id, markdown)`.
const CORPUS: &[(&str, &str)] = &[
    ("platform", PLATFORM),
    ("devices", DEVICES),
    ("people", PEOPLE),
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Group {
    /// Only the headings say which product or site the fact belongs to.
    Heading,
    TableRow,
    Prose,
}

struct Query {
    group: Group,
    doc: &'static str,
    /// Heading titles from the document title down to the section.
    section: &'static [&'static str],
    query: &'static str,
    answer: &'static str,
}

const fn q(
    group: Group,
    doc: &'static str,
    section: &'static [&'static str],
    query: &'static str,
    answer: &'static str,
) -> Query {
    Query {
        group,
        doc,
        section,
        query,
        answer,
    }
}

const OPS: &str = "Harbourline Platform Operations Handbook";
const PLAN: &str = "Calderwood Clinics Field Device Release Plan";
const POLICY: &str = "Tamarind Foods Finance and People Policy";

const QUERIES: &[Query] = &[
    q(Group::Heading, "platform", &[OPS, "Kestrel Gateway", "Limits"],
      "How many calls a minute will the Kestrel front door accept from one customer?",
      "600 requests per minute"),
    q(Group::Heading, "platform", &[OPS, "Marlin Queue", "Limits"],
      "What is the biggest item I can put on Marlin?",
      "256 KB"),
    q(Group::Heading, "platform", &[OPS, "Osprey Archive", "Retention"],
      "After someone leaves us, when does Osprey wipe their documents?",
      "90 days later"),
    q(Group::Heading, "platform", &[OPS, "Marlin Queue", "Rollout"],
      "When do they do version bumps on the Marlin servers?",
      "Sunday morning"),
    q(Group::Heading, "devices", &[PLAN, "Wren monitor", "Battery"],
      "How long can the Wren go unplugged?",
      "nine hours"),
    q(Group::Heading, "devices", &[PLAN, "Heron pump", "Rollout"],
      "How does the new software physically get onto the Heron?",
      "encrypted drive"),
    q(Group::Heading, "devices", &[PLAN, "Heron pump", "Calibration"],
      "How often do we check that the Heron is giving the right dose?",
      "every six months"),
    q(Group::Heading, "devices", &[PLAN, "Finch sensor", "Rollout"],
      "What share of people get the Finch upgrade on day one?",
      "ten percent"),
    q(Group::Heading, "people", &[POLICY, "Hobart cannery", "Expenses"],
      "What do Hobart workers get for food when they are away from the plant?",
      "55 dollars"),
    q(Group::Heading, "people", &[POLICY, "Darwin depot", "Approvals"],
      "How much can the Darwin boss spend without asking anyone higher up?",
      "5,000 dollars"),
    q(Group::Heading, "people", &[POLICY, "Brisbane office", "Leave"],
      "How much holiday do the Brisbane desk workers build up annually?",
      "four weeks of annual leave"),
    q(Group::TableRow, "platform", &[OPS, "Service contact and capacity register"],
      "Who do we ring about the thing that stores message format definitions?",
      "Lena Fischer"),
    q(Group::TableRow, "platform", &[OPS, "Service contact and capacity register"],
      "How quickly must the component that retrieves cold files be back after a failure?",
      "24 hours"),
    q(Group::TableRow, "platform", &[OPS, "Service contact and capacity register"],
      "Which person looks after the service that hands out TLS credentials to machines?",
      "Priyanka Rao"),
    q(Group::TableRow, "devices", &[PLAN, "Verification matrix"],
      "Who is checking that staff can tell the warning sounds apart across a noisy room?",
      "Simulated ward with background noise | Nadia Petrov"),
    q(Group::TableRow, "devices", &[PLAN, "Verification matrix"],
      "Who is testing that the carer's handset copes with dropping off the network?",
      "Luis Ferreira | 2 days | Not started"),
    q(Group::TableRow, "people", &[POLICY, "Approved supplier register"],
      "Who is our person at the firm that provides tins?",
      "Theo Marchetti"),
    q(Group::TableRow, "people", &[POLICY, "Approved supplier register"],
      "When does the agreement for keeping rodents and insects out run out?",
      "30 September 2026"),
    q(Group::TableRow, "people", &[POLICY, "Approved supplier register"],
      "How far ahead must we order the lifting trucks we rent?",
      "4 weeks | Kelly Drummond"),
    q(Group::Prose, "platform", &[OPS, "Incidents"],
      "How often are clients kept informed while something is broken?",
      "every half hour"),
    q(Group::Prose, "platform", &[OPS, "Kestrel Gateway", "Retention"],
      "Do we write down passwords or tokens when recording who hit the edge?",
      "never the request body"),
    q(Group::Prose, "platform", &[OPS, "Osprey Archive", "Rollout"],
      "Whose approval is needed before altering how stored files get erased?",
      "the privacy officer"),
    q(Group::Prose, "devices", &[PLAN, "Release governance"],
      "Can an urgent safety patch skip the regular meeting?",
      "the chair and one other member"),
    q(Group::Prose, "devices", &[PLAN, "Finch sensor", "Known issues"],
      "Why might a diabetic see an alarming number overnight that is not real?",
      "lies on the sensor"),
    q(Group::Prose, "devices", &[PLAN, "Wren monitor", "Known issues"],
      "What workaround are nurses using for the sluggish history graph?",
      "Sunday cleaning round"),
    q(Group::Prose, "people", &[POLICY, "Company rules"],
      "What happens if a vendor sends me an expensive present?",
      "returned or donated"),
    q(Group::Prose, "people", &[POLICY, "Darwin depot", "Facilities"],
      "What precautions apply to heavy lifting outside on very hot days?",
      "ten minutes in every hour"),
    q(Group::Prose, "people", &[POLICY, "Hobart cannery", "Leave"],
      "Can a line worker take time off in February?",
      "stone fruit peak"),
];

fn source_of(doc: &str) -> &'static str {
    CORPUS
        .iter()
        .find(|(id, _)| *id == doc)
        .map(|(_, md)| *md)
        .expect("known doc id")
}

/// Byte range of the section named by `path`, subsections included.
fn section_range(md: &str, path: &[&str]) -> Range<usize> {
    let mut titles: Vec<(usize, &str)> = Vec::new();
    let mut found: Option<(usize, usize)> = None;
    let mut offset = 0;
    for line in md.split_inclusive('\n') {
        let start = offset;
        offset += line.len();
        let level = line.bytes().take_while(|&b| b == b'#').count();
        if level == 0 {
            continue;
        }
        if let Some((found_level, found_start)) = found {
            if level <= found_level {
                return found_start..start;
            }
        }
        titles.retain(|&(l, _)| l < level);
        titles.push((level, line[level..].trim()));
        if found.is_none() && titles.iter().map(|&(_, t)| t).eq(path.iter().copied()) {
            found = Some((level, start));
        }
    }
    let (_, start) = found.unwrap_or_else(|| panic!("no section {path:?}"));
    start..md.len()
}

/// The part of `md` a chunk was cut from: the longest run of whole trailing lines
/// of its text found at `byte_offset`. Skips any prefix the chunker added.
fn source_span(md: &str, text: &str, byte_offset: usize) -> Range<usize> {
    let len = std::iter::once(0)
        .chain(text.match_indices('\n').map(|(at, _)| at + 1))
        .map(|at| &text[at..])
        .find(|own| md[byte_offset..].starts_with(own))
        // A chunk that is only a breadcrumb has no text of its own.
        .map_or(0, str::len);
    byte_offset..byte_offset + len
}

/// Whether `chunk` holds the answer as cut from the expected section.
fn is_hit(query: &Query, chunk: &RetrievedChunk) -> bool {
    if chunk.source_id != query.doc || !chunk.text.contains(query.answer) {
        return false;
    }
    let md = source_of(query.doc);
    let section = section_range(md, query.section);
    let span = source_span(md, &chunk.text, chunk.byte_offset as usize);
    md[section.clone()]
        .match_indices(query.answer)
        .map(|(at, _)| section.start + at)
        .any(|at| span.start <= at && at + query.answer.len() <= span.end)
}

/// Index the corpus with one chunker, run every query and print the results.
/// Returns recall@3.
async fn run_arm(name: &str, embedder: &Bgem3Embedder, chunker: fn(&str) -> Vec<Chunk>) -> f32 {
    let model_id = embedder.model_id().to_string();
    let store = RagStore::open(":memory:").await.expect("open store");
    let mut chunk_count = 0;
    for (doc, md) in CORPUS {
        let chunks = chunker(md);
        let embeddings: Vec<Vec<f32>> = chunks
            .iter()
            .map(|c| embedder.embed(&c.text).expect("embed chunk"))
            .collect();
        let rows: Vec<NewChunk> = chunks
            .iter()
            .zip(&embeddings)
            .map(|(c, emb)| NewChunk {
                text: &c.text,
                byte_offset: c.byte_offset as u64,
                embedding: emb.as_slice(),
            })
            .collect();
        store
            .index_source(doc, "attachment", &model_id, &rows)
            .await
            .expect("index");
        chunk_count += rows.len();
    }

    eprintln!("\n=== {name}: {chunk_count} chunks ===");
    let mut top1 = 0usize;
    let mut top3: Vec<Group> = Vec::new();
    for query in QUERIES {
        let qvec = embedder.embed(query.query).expect("embed query");
        let dense = store
            .retrieve_dense(&qvec, &model_id, K * 2)
            .await
            .expect("dense");
        let lexical = store
            .retrieve_lexical(query.query, K * 2)
            .await
            .expect("lexical");

        let dense_ids: Vec<&str> = dense.iter().map(|c| c.chunk_id.as_str()).collect();
        let lexical_ids: Vec<&str> = lexical.iter().map(|c| c.chunk_id.as_str()).collect();
        let fused = rag_retrieval::rrf_fuse(&[&dense_ids[..], &lexical_ids[..]], K);

        let rank = fused.iter().position(|cid| {
            dense
                .iter()
                .chain(&lexical)
                .find(|c| c.chunk_id == *cid)
                .is_some_and(|c| is_hit(query, c))
        });
        match rank {
            Some(r) => {
                top1 += usize::from(r == 0);
                top3.push(query.group);
            }
            None => eprintln!(
                "miss [{:?}] {:?} (wanted {:?} in {:?})",
                query.group, query.query, query.answer, query.section
            ),
        }
    }

    let total = QUERIES.len();
    let recall = top3.len() as f32 / total as f32;
    eprintln!("recall@1 = {:.2} ({top1}/{total})", top1 as f32 / total as f32);
    eprintln!("recall@{K} = {recall:.2} ({}/{total})", top3.len());
    for group in [Group::Heading, Group::TableRow, Group::Prose] {
        let hits = top3.iter().filter(|g| **g == group).count();
        let of = QUERIES.iter().filter(|q| q.group == group).count();
        eprintln!("  {group:?}: {hits}/{of}");
    }
    recall
}

#[tokio::test]
#[ignore = "requires MINUTIST_BGE_M3_PATH — the bge-m3 GGUF"]
async fn heading_aware_chunking_retrieves_at_least_as_well_as_flat() {
    let Some(path) = model_path() else {
        eprintln!("skip: set MINUTIST_BGE_M3_PATH to the bge-m3 GGUF to run this eval");
        return;
    };
    if !path.exists() {
        eprintln!("skip: MINUTIST_BGE_M3_PATH does not exist: {}", path.display());
        return;
    }

    for query in QUERIES {
        let md = source_of(query.doc);
        assert!(
            md[section_range(md, query.section)].contains(query.answer),
            "{:?} is not in {:?}",
            query.answer,
            query.section
        );
    }

    // CPU (n_gpu_layers = 0) — the eval is small and must run anywhere.
    let embedder = Bgem3Embedder::open(&path, "bge-m3-q8_0", 0).expect("load bge-m3");

    let flat = run_arm("chunk_text", &embedder, |md| {
        rag_retrieval::chunk_text(md, CHUNK_CHARS, CHUNK_OVERLAP)
    })
    .await;
    let markdown = run_arm("chunk_markdown", &embedder, |md| {
        rag_retrieval::chunk_markdown(md, CHUNK_CHARS, CHUNK_OVERLAP)
    })
    .await;

    // Printed only: separates the effect of smaller chunks from that of headings.
    run_arm("chunk_text 512/100", &embedder, |md| {
        rag_retrieval::chunk_text(md, 512, 100)
    })
    .await;

    assert!(flat >= 0.4, "flat recall@{K} = {flat:.2} is below 0.4");
    assert!(
        markdown >= flat,
        "chunk_markdown recall@{K} = {markdown:.2} is below chunk_text's {flat:.2}"
    );
}
